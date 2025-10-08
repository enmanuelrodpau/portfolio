#Some functions are modified from:
# https://github.com/IGNF/FLAIR-1/blob/main/src/zone_detect/slicing_job.py
# https://github.com/osoivan/country-map-generator/blob/main/app.py

from ultralytics import YOLO
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import cv2
import numpy as np
from shapely.geometry import shape, box, mapping
from shapely.ops import transform as shp_transform
from pyproj import Transformer
import rasterio
import geopandas as gpd
from pathlib import Path
from rasterio.windows import Window
from rasterio.features import geometry_window
from rasterio.enums import Resampling
import math
import datetime
import urllib.request as request
import logging 
LOGGER = logging.getLogger(__name__)

# ----------------------------
# Configuration
# ----------------------------
WMS_URL = "https://geo4.service24.rlp.de/wms/rp_dop20.fcgi?REQUEST=GetCapabilities&VERSION=1.1.1&SERVICE=WMS"
WMS_LAYERS = "rp_dop20"
ROOT_PATH = Path(__file__).parent
MODEL_PATH = (ROOT_PATH / "model/best.pt").as_posix()


CONF_THRESH = 0.0
IOU_THRESH = 0.95
MIN_AREA = 0.0
REF_THRESH = 0.0
NUM_DET = 3

device = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------
# Helpers
# ----------------------------

## Slicing job
def create_polygon_from_bounds(x_min, x_max, y_min, y_max):
    return mapping(box(x_min, y_max, x_max, y_min))


def create_box_from_bounds(x_min, x_max, y_min, y_max):
    return box(x_min, y_max, x_max, y_min)


def slice_extent(in_img: str | Path, patch_size: int, margin: int, output_path: str | Path, output_name: str | Path, write_dataframe: bool):
    with rasterio.open(in_img) as src:
        profile = src.profile
        left_overall, bottom_overall, right_overall, top_overall = src.bounds
        resolution = abs(round(src.res[0], 5)), abs(round(src.res[1], 5))

    patch_inference_size = patch_size
    geo_output_size = [
        patch_inference_size * resolution[0],
        patch_inference_size * resolution[1],
    ]
    geo_margin = [
        margin * resolution[0],
        margin * resolution[1],
    ]
    geo_step = [
        geo_output_size[0] - (2 * geo_margin[0]),
        geo_output_size[1] - (2 * geo_margin[1]),
    ]

    min_x, min_y = left_overall, bottom_overall
    max_x, max_y = right_overall, top_overall

    tmp_list = []
    for x_coord in np.arange(min_x - geo_margin[0], max_x + geo_margin[0], geo_step[0]):
        for y_coord in np.arange(min_y - geo_margin[1], max_y + geo_margin[1], geo_step[1]):
            if x_coord + geo_output_size[0] > max_x + geo_margin[0]:
                x_coord = max_x + geo_margin[0] - geo_output_size[0]
            if y_coord + geo_output_size[1] > max_y + geo_margin[1]:
                y_coord = max_y + geo_margin[1] - geo_output_size[1]

            left = x_coord + geo_margin[0]
            right = x_coord + geo_output_size[0] - geo_margin[0]
            bottom = y_coord + geo_margin[1]
            top = y_coord + geo_output_size[1] - geo_margin[1]
            col, row = int((y_coord - min_y) // resolution[0]) + 1, int((x_coord - min_x) // resolution[1]) + 1
            row_d = {
                "id": str(f"{1}-{row}-{col}"),
                "output_id": output_name,
                "job_done": 0,
                "left": left,
                "bottom": bottom,
                "right": right,
                "top": top,
                "left_o": left_overall,
                "bottom_o": bottom_overall,
                "right_o": right_overall,
                "top_o": top_overall,
                "geometry": create_box_from_bounds(x_coord, x_coord + geo_output_size[0], y_coord, y_coord + geo_output_size[1]),
            }
            tmp_list.append(row_d)

    gdf_output = gpd.GeoDataFrame(tmp_list, crs=profile["crs"], geometry="geometry")

    if write_dataframe:
        gdf_output.to_file((Path(output_path) / f"{output_name}_detection.gpkg").as_posix(), driver="GPKG")

    return gdf_output, profile, resolution

## Data preprocessing


class Prediction_Dataset(Dataset):
    
    def __init__(self, 
                 dataframe,
                 img_path,
                 resolution,
                 bands,
                 patch_detection_size,
                 
                ):
        
        
        self.dataframe = dataframe
        self.img_path = img_path
        self.resolution = resolution
        self.bands = bands
        self.height = self.width = patch_detection_size
        
        
        self.big_image = rasterio.open(self.img_path)   
        
    def __len__(self):
        return len(self.dataframe)  


    def close_raster(self):
        if self.big_image and not self.big_image.closed:
            self.big_image.close()  


    def __getitem__(self, index):
        try: 
            
            
            src = self.big_image
            bounds = self.dataframe.at[index, 'geometry'].bounds
            window = rasterio.windows.from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], src.meta["transform"])
            patch_img = src.read(
                indexes=self.bands,
                window=window,
                out_shape=(len(self.bands), self.height, self.width),
                resampling=Resampling.bilinear,
                boundless=True,
            )

            arr = patch_img[::-1, ...].copy()

            arr = min_max_normalize(arr, [24.0, 26.0, 15.0], [148.0, 158.0, 162.0])
            arr = np.clip(arr, 0, 1)
            
            return {
                "image": torch.as_tensor(arr, dtype=torch.float),
                "index": torch.from_numpy(np.asarray([index])).int()
            }            
                     
        except rasterio._err.CPLE_BaseError as error:
            LOGGER.warning(f"CPLE error {error}")    

def min_max_normalize(arr, q_low, q_hi):
    arr = arr.astype(np.float32, copy=False)
    q_low = np.asarray(q_low, dtype=arr.dtype)
    q_hi = np.asarray(q_hi, dtype=arr.dtype)
    y = np.exp(np.array(-12.0, dtype=arr.dtype))
    arr -= q_low[:, None, None]
    denom = (q_hi - q_low)[:, None, None] + y
    arr /= denom
    return arr

## Model inference
def load_model(model_pth):
    model_pth = Path(model_pth)
    model = YOLO(model_pth.as_posix())
    
    model=model.to(device)
    _ = model.predict(source=np.zeros((512,512,3), dtype=np.uint8), 
                      device=device, 
                      conf=0.0, iou=0.95, 
                      verbose=False)
    return model
    

def run_predictions(model, img_pth):
    
    img_pth = Path(img_pth)
    output_path = img_pth.parent / "mask"
    output_path.mkdir(parents=True, exist_ok=True)

    output_name = img_pth.name
    
    bands = [1, 2, 3]
    margin, img_pixels_detection = 128, 512

    sliced_dataframe, profile, _resolution = slice_extent(
        in_img=img_pth,
        patch_size=img_pixels_detection,
        margin=margin,
        output_path=output_path,
        output_name=output_name.replace(".tif", ".gpkg"),
        write_dataframe=False,
    )
    
    
    dataset = Prediction_Dataset(dataframe=sliced_dataframe,
                            img_path=img_pth,
                            resolution=_resolution,
                            bands=bands, 
                            patch_detection_size=img_pixels_detection
                            )    
    
    data_loader = DataLoader(dataset,
                             batch_size=64,
                             num_workers=0,
                             pin_memory=False,
                             )

    out_overall_profile = profile.copy()
    out_overall_profile.update(
        {
            "dtype": "uint8",
            "compress": "LZW",
            "driver": "GTiff",
            "BIGTIFF": "YES",
            "tiled": True,
            "blockxsize": img_pixels_detection,
            "blockysize": img_pixels_detection,
        }
    )

    out_overall_profile["count"] = 1
    path_out = (output_path / output_name.replace("wms", "msk")).as_posix()
    out = rasterio.open(path_out, "w+", **out_overall_profile)
    out.close()
    
    pred_by_id = {}
    for sample in data_loader:
        imgs = sample["image"]
        idxs = sample["index"].cpu().numpy().ravel().tolist()
        results = model.predict(source=imgs, conf=CONF_THRESH, iou=IOU_THRESH,
                                verbose=False, task="segment", max_det=NUM_DET, device=device)
        for i, res in enumerate(results):
            res = res.cpu()
            merged_mask, _ = refine_seg_masks(res, thres=REF_THRESH, min_area=MIN_AREA,
                                              resolution=0.2, return_vis=False)
            if merged_mask is not None:
                pred_by_id[idxs[i]] = merged_mask.astype(np.uint8)[np.newaxis, ...]

    with rasterio.open(path_out, "r+") as out:
         for index, new_pred in pred_by_id.items():        
            prediction = new_pred[:, 0 + margin : img_pixels_detection - margin, 0 + margin : img_pixels_detection - margin]
            sliced_patch_bounds = create_polygon_from_bounds(
                sliced_dataframe.at[index, "left"],
                sliced_dataframe.at[index, "right"],
                sliced_dataframe.at[index, "bottom"],
                sliced_dataframe.at[index, "top"],
            )

            Hm, Wm = prediction.shape[1], prediction.shape[2]
            win_f = geometry_window(out, [sliced_patch_bounds], pixel_precision=6)
            col_off = int(np.floor(win_f.col_off))
            row_off = int(np.floor(win_f.row_off))
            window_write = Window(col_off, row_off, Wm, Hm)

            #existing = out.read(1, window=window_write)
            #combined = np.maximum(existing, prediction[0])
            combined=prediction[0]

            out.write(combined, window=window_write, indexes=1)
    return path_out

_TO_25832 = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform

## Output postprocessing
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
    Hc, Wc = masks.shape[-2], masks.shape[-1]
    r_w = Wc / float(orig_w)
    r_h = Hc / float(orig_h)
    r = min(r_w, r_h)
    new_w = int(round(orig_w * r))
    new_h = int(round(orig_h * r))
    new_w = max(1, min(new_w, Wc))
    pad_w, pad_h = Wc - new_w, Hc - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2
    cropped = masks[:, pad_top:pad_top+new_h, pad_left:pad_left+new_w]
    cropped = cropped.unsqueeze(1).float()
    resized = F.interpolate(cropped, size=(orig_h, orig_w), mode="nearest")
    return (resized.squeeze(1) > 0.5).to(torch.uint8) 

## DOP download utilities
def bbox_25832_from_feature(feature: dict):
    geom = shape(feature["geometry"] if feature.get("type") == "Feature" else feature)
    geom_utm = shp_transform(_TO_25832, geom)
    return geom_utm.bounds  # meters


def dims_from_bbox_utm(bbox, *, meters_per_px: float | None = None, max_px: int = 1500):
    minx, miny, maxx, maxy = bbox
    w_m = maxx - minx
    h_m = maxy - miny
    if w_m <= 0 or h_m <= 0:
        raise ValueError("Invalid bbox extent.")
    if meters_per_px is None:
        meters_per_px = max(w_m, h_m) / max_px
    width = max(1, int(math.ceil(w_m / meters_per_px)))
    height = max(1, int(math.ceil(h_m / meters_per_px)))
    return width, height, meters_per_px


def build_getmap_url_25832(bbox_utm, width, height, fmt="image/tiff"):
    minx, miny, maxx, maxy = bbox_utm
    base_url = "https://geo4.service24.rlp.de/wms/rp_dop20.fcgi?language=ger&SERVICE=WMS&VERSION=1.1.1&REQUEST=GetMap&LAYERS="
    url = f"{base_url}{WMS_LAYERS}&STYLES=default&SRS=EPSG:25832&BBOX={minx},{miny},{maxx},{maxy}&FORMAT={fmt}&WIDTH={str(width)}&HEIGHT={str(height)}"
    return url


def download_wms_geotiff_25832(bbox_utm, width, height, out_path, *, fmt="image/tiff"):
    url = build_getmap_url_25832(bbox_utm, width, height, fmt=fmt)
    request.urlretrieve(url, out_path)
    return out_path


def bbox_from_geojson(geom: dict):
    if geom.get("type") == "Feature":
        geom = geom["geometry"]
    coords = geom.get("coordinates")
    if geom.get("type") == "Polygon":
        ring = coords[0]
    elif geom.get("type") == "MultiPolygon":
        ring = coords[0][0]
    else:
        raise ValueError("Only Polygon/MultiPolygon selections are supported.")
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


def fetch_wms_image(map_widget, *, save_dir="wms_downloads", mpp=0.2, fmt="image/tiff"):
    feature = getattr(map_widget, "_last_feature", None)
    if not feature:
        raise RuntimeError("No selection found. Draw a polygon or rectangle on the map first.")
    bbox_utm = bbox_25832_from_feature(feature)
    width_px, height_px, _mpp_out = dims_from_bbox_utm(bbox_utm, meters_per_px=mpp)
    save_dir=Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"wms_{int(bbox_utm[0])}_{int(bbox_utm[1])}_{ts}"
    ext = ".tif" if fmt in ("image/tiff", "image/geotiff", "image/geotiff8") else ".png"
    fpath = (save_dir/f'{base}{ext}').as_posix()
    download_wms_geotiff_25832(bbox_utm, width_px, height_px, fpath, fmt=fmt)

    return fpath
