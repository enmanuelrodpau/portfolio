from pathlib import Path
import random
import numpy as np
import yaml
import torch
import cv2
import numpy as np
import torch.nn.functional as F
import rasterio
def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def load_cfg(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def min_max_normalize(tensor, q_low, q_hi):
    dtype = tensor.dtype
    q_low = torch.as_tensor(q_low, dtype=dtype, device=tensor.device)
    q_hi = torch.as_tensor(q_hi, dtype=dtype, device=tensor.device)
    x = torch.tensor(-12.0)
    y = torch.exp(x)
    tensor.sub_(q_low[:, None, None]).div_((q_hi[:, None, None].sub_(q_low[:, None, None])).add(y))
    return tensor

def refine_seg_masks(yolo_output, thres: float, min_area: float, resolution: float, return_vis: bool):
    if yolo_output.masks is None or yolo_output.masks.data.numel() == 0:
        merged_mask = None
    else:
        masks = yolo_output[0].masks.data
        orig_h, orig_w = yolo_output[0].orig_img.shape[:2]
        masks = unpad_and_resize_masks(masks, orig_h, orig_w, imgsz=512)
        C,H,W=masks.shape
        masks = masks.sum(dim=0)/C
        merged = (masks > thres)
        merged_np = (merged.cpu().numpy().astype(np.uint8) * 255)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(merged_np, connectivity=8)
        keep = np.zeros_like(merged_np)
        for i in range(1, num):
            estimated_area = stats[i, cv2.CC_STAT_AREA]*(resolution**2) 
            if estimated_area >= min_area:
                keep[labels == i] = 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, kernel, iterations=1)
        merged_mask = keep
    polys = []
    if merged_mask is not None and merged_mask.any():
        cnts, _ = cv2.findContours(merged_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            eps = 0.01 * cv2.arcLength(c, True)
            c = cv2.approxPolyDP(c, eps, True)
            polys.append(c)
    img = cv2.cvtColor(yolo_output.orig_img, cv2.COLOR_BGR2RGB)
    vis = None
    if return_vis:
        if merged_mask is not None:
            overlay = img.copy()
            overlay[merged_mask > 0] = (0, 255, 0)
            vis = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
            cv2.drawContours(vis, polys, -1, (0, 0, 255), 2)
    return merged_mask, vis


def unpad_and_resize_masks(masks, orig_h, orig_w, imgsz=512):

    device = masks.device
    Hc, Wc = masks.shape[-2], masks.shape[-1]
    r_w = Wc / float(orig_w)
    r_h = Hc / float(orig_h)
    r = min(r_w, r_h)
    new_w = int(round(orig_w * r))
    new_h = int(round(orig_h * r))
    new_w = max(1, min(new_w, Wc))
    new_h = max(1, min(new_h, Hc))

    
    
    pad_w, pad_h = Wc - new_w, Hc - new_h
    pad_left, pad_right = pad_w // 2, pad_w - (pad_w // 2)
    pad_top,  pad_bottom = pad_h // 2, pad_h - (pad_h // 2)
    cropped = masks[:, pad_top:pad_top+new_h, pad_left:pad_left+new_w]
    cropped = cropped.unsqueeze(1).float()
    resized = F.interpolate(cropped, size=(orig_h, orig_w), mode="nearest")
    return (resized.squeeze(1) > 0.5).to(torch.uint8) 

def read_img(raster_file, channels) -> np.ndarray:
    with rasterio.open(raster_file) as src:
        arr = src.read(channels)
    return arr

def save_mask(mask,  image, file_out, bands):
    with rasterio.open(image) as src:
        transform = src.transform
        crs = src.crs
        r_dtype = mask.dtype

    with rasterio.open(
        file_out,
        "w",
        driver="GTiff",
        height=mask.shape[1],
        width=mask.shape[2],
        count=bands,
        dtype=r_dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        for band in range(bands):
            dst.write(mask[band, :, :], band + 1)
 