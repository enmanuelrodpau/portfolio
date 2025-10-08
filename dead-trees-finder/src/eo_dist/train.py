from __future__ import annotations
from pathlib import Path
import mlflow
from ultralytics import YOLO
from .utils import load_cfg, ensure_dir, set_seed
#from ultralytics import settings
#settings.update({"mlflow": True})

def train(cfg_path: str = "configs/default.yaml"):
    cfg = load_cfg(cfg_path)
    set_seed(cfg["seed"])
    ensure_dir(cfg["paths"]["outputs_dir"])

    mlflow.set_tracking_uri(cfg["tracking"]["mlflow_uri"])
    mlflow.set_experiment(cfg["tracking"]["experiment"])
    run_name = cfg["tracking"]["run_name"]

    data_yaml = cfg["paths"]["yolo_yaml"]
    base_w = cfg["model"]["base_weights"]
    model = YOLO(base_w)

    with mlflow.start_run(run_name=run_name, log_system_metrics=True):
        params = {
            "conf": cfg["confidence"],
            "iou": cfg["iou"],
            "epochs": cfg["epochs"],
            "patience": cfg["patience"],
            "batch": cfg["batch"],
            "imgsz": cfg["imgsz"],
            "optimizer": cfg["optimizer"],
            "lr0": cfg["lr0"],
            "momentum": cfg["momentum"],
            "deterministic": True,
            "seed": cfg["seed"],
            "exist_ok": True,
            "amp": False,
            "cos_lr": cfg["cos_lr"],
            "retina_masks": True,
            # augs
            **cfg["augment"],
        }
        
        mlflow.log_params({k: v for k, v in params.items() if k != "imgsz"})
        mlflow.log_params({'yolo_model': cfg["model"]["base_weights"]})

        results = model.train(data=data_yaml, project=cfg["paths"]["outputs_dir"], name=cfg["project_name"], **params)

        out = Path(cfg["paths"]["outputs_dir"])
        candidates = sorted(out.glob(f"{cfg['project_name']}*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        save_dir = candidates[0].parent.parent if candidates else None
        
        best = Path(save_dir) / "weights" / "best.pt"
        if best.exists():
            mlflow.log_artifact(best.as_posix(), artifact_path="weights")

        if cfg["deployment"]["export_onnx"]:
            onnx_path = best.with_suffix(".onnx")
            model.export(format="onnx", dynamic=cfg["deployment"]["export_dynamic"], simplify=cfg["deployment"]["export_simplify"], imgsz=cfg["imgsz"])
            if onnx_path.exists():
                mlflow.log_artifact(onnx_path.as_posix(), artifact_path="export")
        return results
