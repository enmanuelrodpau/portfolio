from pathlib import Path
from ultralytics import YOLO
import torch
from .utils import load_cfg, refine_seg_masks
import cv2
from pathlib import Path
from torchmetrics import MetricCollection, JaccardIndex, Precision, Recall, Accuracy, F1Score
import pandas as pd
import numpy as np
from tqdm import tqdm

def eval(cfg_path: str = "configs/default.yaml"):
    cfg = load_cfg(cfg_path)
    out = Path(cfg["paths"]["outputs_dir"])
    candidates = sorted(out.glob(f"{cfg['project_name']}*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    save_dir = candidates[0].parent.parent if candidates else None
    
    trained_w = Path(save_dir) / "weights" / cfg['model']['trained_weights']
    
    model = YOLO(trained_w)
    
    data_path = cfg["paths"]["yolo_data_dir"]
    test_pth= Path(data_path)
    test_pth_images = test_pth / "test"/ "images"
    test_pth_masks = test_pth / "test"/ "masks"
    test_images = list(test_pth_images.glob("*.jpg"))

    test_masks = [(test_pth_masks / (x.name).replace("jpg", "png")).as_posix() for x in test_images]
    test_images = [x.as_posix() for x in test_images]
    
    
    metrics = MetricCollection({
                        'Accuracy': Accuracy( multidim_average='global', average=None, ignore_index=None, task="binary"),
                        'F1': F1Score( multidim_average='global', average=None, ignore_index=None, task="binary"),
                        'Precision': Precision( multidim_average='global', average=None, ignore_index=None, task="binary"),
                        'Recall': Recall( multidim_average='global', average=None, ignore_index=None, task="binary"),
                        'IoU': JaccardIndex( average=None, ignore_index=None, task="binary")
                    })
    
    conf_thres = float( cfg["eval"]["conf_thres"])
    iou_thres  = float( cfg["eval"]["iou_thres"])
    max_det    = int( cfg["eval"]["max_det"])
    thres_mask = float( cfg["eval"]["thres_mask"])
    min_area   = float( cfg["eval"]["min_area"])
    resolution = float(cfg["eval"]["resolution"])
    
    
    for img_pth,msk_pth in tqdm(
            zip(test_images, test_masks),
            total=min(len(test_images), len(test_masks))):

            gT=(cv2.imread(msk_pth, cv2.IMREAD_GRAYSCALE)/255).astype(np.uint8)
            if np.max(gT) >0.5:
                tile=(img_pth.split('/')[-1]).replace(".jpg", "")
                result = model.predict(source=img_pth, 
                                               task="segment",
                                            conf=conf_thres,
                                           iou=iou_thres,
                                           retina_masks=True,
                                           max_det=max_det,
                                           imgsz=cfg["imgsz"],
                                              verbose=False)[0]
            
                
                merged_mask, _ = refine_seg_masks(result, thres=thres_mask, min_area=min_area, resolution=resolution)
                
                preds=(merged_mask/255).astype(np.uint8)
                preds=torch.from_numpy(preds)
                msk = torch.from_numpy(gT)
                metrics.update(preds, msk)
    
    metrics_dict = metrics.compute()
    metrics_dict = {key: metrics_dict[key].cpu().numpy().tolist() for key in metrics_dict.keys()}
    metrics.reset()
    metrics_df = pd.DataFrame(metrics_dict, index=[0])
    out_file=(out.parent/"test_set_metrics.csv").as_posix()
    metrics_df.to_csv(out_file)
    print(metrics_df)
    
    print(f"Test set results saved to: {out_file}")
    

