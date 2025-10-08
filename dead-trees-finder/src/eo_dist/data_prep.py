from __future__ import annotations
from pathlib import Path
from typing import List, Dict
import numpy as np
import cv2
import torch
import json
import yaml
import rasterio
from tqdm import tqdm
from dataclasses import dataclass
from .utils import ensure_dir, min_max_normalize

@dataclass
class PrepConfig:
    path_data: Path
    save_dir: Path
    cls_names: list[str]
    resolution: float = 0.2
    min_area: float = 100.0
    filter_class: bool = True
    class_index: int = 1
    binarize: bool = True
    to_instances: bool = True
    nomalize_images: bool = True

def mask_to_polygons(mask, epsilon=1.0):
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if len(c) > 2:
            poly = c.reshape(-1).tolist()
            if len(poly) > 4:
                polys.append(poly)
    return polys

def read_img(raster_file: str, channels: List[int]) -> np.ndarray:
    with rasterio.open(raster_file) as src:
        arr = src.read(channels)
    return arr

def mask_to_instances(mask: np.ndarray, min_area: float, resolution: float) -> np.ndarray:
    _, bw = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8, ltype=cv2.CV_32S)
    areas = stats[:, cv2.CC_STAT_AREA]*(resolution**2)
    keep = np.where(areas >= min_area)[0]
    filtered = np.zeros_like(labels, dtype=np.int32)
    for new_id, lbl in enumerate(keep, start=1):
        if lbl == 0:
            continue
        filtered[labels == lbl] = new_id
    return filtered

def convert_tile(tile: str, split: str, cfg: PrepConfig):
    img_file = f"{tile}.tif"
    image_path = cfg.path_data / split / "image" / img_file
    mask_path  = cfg.path_data / split / "mask"  / img_file

    mask = cv2.imread(mask_path.as_posix(), cv2.IMREAD_GRAYSCALE)
    
    if cfg.filter_class:
        mask=np.where(mask==cfg.class_index, cfg.class_index,0)
    
    if cfg.binarize:
        mask = np.where(mask > 0, 1, 0).astype("uint8")

    if cfg.to_instances:
        inst = mask_to_instances(mask, min_area=cfg.min_area, resolution=cfg.resolution)
    else:
        inst = mask
    
    if split == "test":
        msk_out_pth = (cfg.save_dir / split / "masks")
        ensure_dir(msk_out_pth)
        file_out = (msk_out_pth / f"{tile}.png").as_posix()
        binmask = (inst > 0).astype(np.uint8) * 255
        cv2.imwrite(file_out, binmask)
        
        
    images = {
        "id": 1,
        "file_name": img_file.replace(".tif", ".jpg"),
        "height": inst.shape[0],
        "width": inst.shape[1],
        "split": split,
    }

    anns = []
    for value in np.unique(inst):
        if value == 0:
            continue
        obj_mask = (inst == value).astype(np.uint8) * 255
        for poly in mask_to_polygons(obj_mask):
            anns.append({
                "id": len(anns) + 1,
                "image_id": 1,
                "category_id": 0,  # single class
                "segmentation": [poly],
                "area": float(cv2.contourArea(np.array(poly).reshape(-1, 2))) * (cfg.resolution**2),
                "bbox": list(cv2.boundingRect(np.array(poly).reshape(-1, 2))),
                "iscrowd": 0
            })

    out = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": cfg.cls_names}]}
    return out

def coco_to_yolo(image_dict: dict, ann_list: list[dict], split: str, cfg: PrepConfig):
    ensure_dir(cfg.save_dir / split / "images")
    ensure_dir(cfg.save_dir / split / "labels")
    
    filename = image_dict["file_name"]
    w, h = image_dict["width"], image_dict["height"]

    # labels
    label_path = (cfg.save_dir / split / "labels" / f"{Path(filename).stem}.txt").as_posix()
    with open(label_path, "w") as f:
        for ann in ann_list:
            polygon = ann["segmentation"][0]
            norm = [f"{(c / w):.6f}" if i % 2 == 0 else f"{(c / h):.6f}" for i, c in enumerate(polygon)]
            f.write("0 " + " ".join(norm) + "\n")

    # image save as RGB JPG
    src_path = cfg.path_data / split / "image" / filename.replace(".jpg", ".tif")
    arr = read_img(src_path.as_posix(), channels=[3,2,1])
    
    if cfg.nomalize_images:
        arr = torch.from_numpy(arr).float()
        arr = min_max_normalize(arr, [24.0, 26.0, 15.0], [148.0, 158.0,162.0])
        arr = (arr*255).numpy()
    arr = np.transpose(arr, (1,2,0))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    cv2.imwrite((cfg.save_dir / split / "images" / filename).as_posix(), arr, [cv2.IMWRITE_JPEG_QUALITY, 100])

def run_prepare(tiles: list[str], splits: list[str], cfg: PrepConfig):
    # Write split-wise COCO and YOLO
    for split in ["train", "validation", "test"]:
        ensure_dir(cfg.save_dir / split / "images")
        ensure_dir(cfg.save_dir / split / "labels")

    split_to_items = {"train": [], "validation": [], "test": []}
    for tile, s in tqdm(list(zip(tiles, splits)), total=min(len(tiles), len(splits))):
        coco = convert_tile(tile, s, cfg)
        split_to_items[s].append(coco)
    for split, items in split_to_items.items():
        if not items:
            continue
        merged = {"images": [it["images"] for it in items], "annotations": [it["annotations"] for it in items]}
        (cfg.save_dir / f"{split}_coco_annotations.json").write_text(json.dumps(merged))

        # YOLO files
        for it in items:
            coco_to_yolo(it["images"], it["annotations"], it["images"]["split"], cfg)

    # write dataset YAML
    dataset_yaml = {
        "names": cfg.cls_names,
        "nc": len(cfg.cls_names),
        "test": (cfg.save_dir / "test" / "images").as_posix(),
        "train": (cfg.save_dir / "train" / "images").as_posix(),
        "val": (cfg.save_dir / "validation" / "images").as_posix(),
    }
    with open((cfg.save_dir / "config.yaml").as_posix(), "w") as f:
        yaml.dump(dataset_yaml, f)
    return cfg.save_dir
