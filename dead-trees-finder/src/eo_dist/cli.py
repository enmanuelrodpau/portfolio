import typer
from rich import print
from .train import train as train_fn
from .eval import eval as test_fn
from .data_prep import PrepConfig, run_prepare
from .utils import load_cfg
import pandas as pd
from pathlib import Path

app = typer.Typer(add_completion=False, no_args_is_help=True)

@app.command()
def prepare(
    cfg_path: str = typer.Option("configs/default.yaml", help="Path to config YAML."),
    #metadata_csv: str = typer.Option("./data/metadata_c_bim_date_weights.csv", help="Metadata with tile_name & split"),
    #class_index: int = typer.Option(2, help="Class index to keep from masks"),
):
    cfg = load_cfg(cfg_path)
    metadata_csv=cfg["paths"]['metadata_path']
    df = pd.read_csv(metadata_csv)
    tiles = df["tile_name"].tolist()
    splits = df["split"].tolist()

    prep_cfg = PrepConfig(
        path_data=Path(cfg["paths"]["raw_data_dir"]),
        save_dir=Path(cfg["paths"]["yolo_data_dir"]),
        cls_names=["dist"],
        resolution=0.20,
        min_area=100.0,
        filter_class= cfg["labels"]["filter_class"],
        class_index=cfg["labels"]["class_index"],
        binarize=True,
        to_instances=True,
    )
    out = run_prepare(tiles, splits, prep_cfg)
    print(f"[bold green]Data prepared at[/]: {out}")

@app.command()
def train(cfg_path: str = typer.Option("configs/default.yaml")):
    train_fn(cfg_path)

@app.command()    
def test(cfg_path: str = typer.Option("configs/default.yaml")):
    test_fn(cfg_path)

if __name__ == "__main__":
    app()
