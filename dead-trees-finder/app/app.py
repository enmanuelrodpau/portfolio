# Shiny for Python + ipyleaflet + Ultralytics YOLO11
# Purpose: Let users draw/select an area run instance segmentation on DOP from RLP using YOLO11
# and provide a ZIP download.

from shiny import App, ui, reactive, render
from shinywidgets import output_widget, register_widget
from ipyleaflet import (
    Map, basemaps, basemap_to_tiles,
    LayersControl,
    FullScreenControl,
    WMSLayer,
    DrawControl,
    projections,
)
from ipywidgets import HTML, Layout
from zipfile import ZipFile
import io
from pathlib import Path
import shutil
import geopandas as gpd
from shared import (fetch_wms_image, 
                    run_predictions,
                    bbox_from_geojson,
                    load_model,
)

import torch
# ----------------------------
# Configuration
# ----------------------------
ROOT_PATH = Path(__file__).parent
WMS_URL = "https://geo4.service24.rlp.de/wms/rp_dop20.fcgi?REQUEST=GetCapabilities&VERSION=1.1.1&SERVICE=WMS"
WMS_LAYERS = "rp_dop20" 
WMS_SRS = {"EPSG": 4326} 
WMS_FORMAT = "image/png"
WMS_TRANSPARENT = False

MODEL_PATH = (ROOT_PATH / "model/best.pt").as_posix()

CONF_THRESH = 0.0
IOU_THRESH = 0.95
MIN_AREA = 0.0
REF_THRESH = 0.0
NUM_DET = 3
device="cuda:0" if torch.cuda.is_available() else "cpu" 
PLZ_GPKG = (ROOT_PATH /  "data/deu_plz.gpkg").as_posix()
plz_dat = gpd.read_file(PLZ_GPKG)
plz_dat["plz"] = plz_dat["plz"].astype(str)

_plz_centers = (
    plz_dat.to_crs(4326)
    .assign(_center=lambda df: df.geometry.centroid)
    .loc[:, ["plz", "_center"]]
)


# ----------------------------
# Utilities
# ----------------------------


def build_map():
    m = Map(
        scroll_wheel_zoom=True,
        center=(50.0240452, 7.76977505),
        zoom=15,
    )
    basemap_to_tiles(basemaps.OpenStreetMap.Mapnik) 
    wms = WMSLayer(
        name="DOP (RLP)",
        url=WMS_URL,  
        layers=WMS_LAYERS,
        format=WMS_FORMAT,
        transparent=WMS_TRANSPARENT,
        version="1.1.1",
        crs=projections.EPSG4326,
        attribution="RLP DOP20 WMS",
    )
    m.add(wms)

    m.add_control(LayersControl(position="topright"))
    m.add_control(FullScreenControl())

    dc = DrawControl(
        polygon={"shapeOptions": {"color": "#ff0000"}},
        rectangle={"shapeOptions": {"color": "#ff0000"}},
        circlemarker={},
    )
    m.add(dc)

    m._last_feature = None

    def handle_draw(target, action, geo_json):
        m._last_feature = geo_json

    dc.on_draw(handle_draw)

    m.add_control(HTML("<div style='background:white;padding:4px;border-radius:4px'>Draw a polygon/rectangle, then click 'Run detection'.</div>"))
    m.layout = Layout(height="70vh", width="100%")
    return m

def read_filter_plz(plz: str):
    location = plz_dat[plz_dat["plz"] == plz]
    xy = location["geometry"].centroid
    xy_4326 = xy.to_crs(4326)
    map_center = (xy_4326.iloc[0].y, xy_4326.iloc[0].x)
    return map_center


def info_label(text, tooltip):
    return ui.TagList(ui.span(text), ui.span(" ⓘ", title=tooltip, style="cursor: help; margin-left:6px;"))


# ----------------------------
# Shiny UI
# ----------------------------
app_ui = ui.page_fluid(
    ui.h2("Dead Trees Finder"),
    ui.page_sidebar(
        ui.sidebar(
            ui.input_text("plz_code", "Postal code", placeholder="e.g. 54422"),
            ui.input_action_button("plz_go", "Find location"),
            ui.input_task_button("run", "Run detection"),
            ui.input_numeric(
                "area",
                info_label(
                    "Min area (m²)",
                    "Filter results by disturbance size. Patches smaller than this area will be excluded.",
                ),
                MIN_AREA,
                min=0.0,
                max=1000.0,
            ),
            ui.input_numeric(
                "det",
                info_label(
                    "Max detections",
                    "Maximum number of detection instances to return. Limits how many objects the YOLO model outputs.",
                ),
                NUM_DET,
                min=1,
                max=300,
            ),
            ui.input_slider(
                "conf",
                info_label(
                    "Confidence threshold",
                    "Minimum confidence score for YOLO detections. Detections below this value are ignored.",
                ),
                min=0.0,
                max=1.0,
                value=CONF_THRESH,
                step=0.05,
            ),
            ui.input_slider(
                "iou",
                info_label(
                    "IoU threshold",
                    "YOLO parameter: 'iou'  IoU threshold for Non-Maximum Suppression. Controls how overlapping detections are merged or filtered.",
                ),
                min=0.0,
                max=1.0,
                value=IOU_THRESH,
                step=0.05,
            ),
            ui.input_slider(
                "msk",
                info_label(
                    "Refine threshold",
                    "Determines how many detections must agree on a pixel before it is kept. ",
                ),
                min=0.0,
                max=1.0,
                value=REF_THRESH,
                step=0.05,
            ),
            ui.hr(),
            ui.download_button("download_zip", "Download results"),
        ),
        ui.div(output_widget("map"), ui.output_text("status"), style="width: 100%;"),
    ),
)


# ----------------------------
# Shiny Server
# ----------------------------
def server(input, output, session):
    m = build_map()
    register_widget("map", m)

    
    @reactive.effect
    @reactive.event(input.plz_go)
    def _recenter_to_plz():
        code = (input.plz_code() or "").strip()
        if not code:
            rv_set("status", "Enter a postal code.")
            return
        center = read_filter_plz(code)
        if center is None:
            rv_set("status", f"Postal code “{code}” not found.")
            return
        m.center = center
        m.zoom = 12

    def rv_get(key):
        return rv.get()[key]

    def rv_set(key, value):
        d = rv.get().copy() 
        d[key] = value
        rv.set(d)

    rv = reactive.Value(
        {
            "input_tif": None,
            "mask_tif": None,
            "last_geojson": None,
            "bbox": None,
        }
    )

    @reactive.effect
    @reactive.event(input.conf, input.iou)
    def _update_thresholds():
        global CONF_THRESH, IOU_THRESH, REF_THRESH, MIN_AREA, NUM_DET
        CONF_THRESH = float(input.conf())
        IOU_THRESH = float(input.iou())
        REF_THRESH = float(input.msk())
        MIN_AREA = float(input.area())
        NUM_DET = int(input.det())

    @render.text
    def status():
        if rv_get("last_geojson") is None:
            return "No area selected yet."
        if rv_get("mask_tif") is None:
            return "Area selected; click 'Run detection'."
        return "Detection complete. Use the download button to get results."
    
    @reactive.effect
    @reactive.event(input.run)
    def _run_detection():
        feature = getattr(m, "_last_feature", None)

        if not feature:
            ui.notification_show("Please draw a polygon or rectangle on the map first.", type="warning")
            return

        bbox = bbox_from_geojson(feature)

        rv_set("last_geojson", feature)
        rv_set("bbox", bbox)

        try:
            img_pth = fetch_wms_image(m)
            model=load_model(MODEL_PATH)
            mask_path = run_predictions(model, img_pth)
            img_pth = Path(img_pth)
            rv_set("input_tif", img_pth.as_posix())
            rv_set("mask_tif", mask_path)
        except Exception as e:
            ui.notification_show(f"WMS error: {e}", type="error")
            return

    @render.download(filename="detection_results.zip")
    def download_zip():
        input_tif = rv_get("input_tif")  
        mask_tif = rv_get("mask_tif") 

        if not input_tif or not mask_tif:
            raise FileNotFoundError("No results available yet  run detection first.")

        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as zf:
            zf.write(input_tif, arcname=Path(input_tif).name)
            zf.write(mask_tif, arcname=Path(mask_tif).name)

        buffer.seek(0)
        return buffer

    @render.text
    def bbox_text():
        return rv_get("bbox_text") or ""

    @render.text
    def save_text():
        return rv_get("save_text") or ""
    
    temp_dirs = [Path("wms_downloads"), Path("mask")]

    @session.on_ended
    def _cleanup():
        for d in temp_dirs:
            if d.exists():
                try:
                    shutil.rmtree(d)
                    print(f"✅ Cleaned up directory: {d}")
                except Exception as e:
                    print(f"⚠️ Could not remove {d}: {e}")


app = App(app_ui, server)
