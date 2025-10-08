# EO Dead standing trees Instance Segmentation (YOLO11)

Production-ready project to demonstrate end-to-end EO ML workflow:
- Data preparation from semantic masks to YOLO11 instance segmentation
- Reproducible training with MLflow experiment tracking
- CI with lint + tests + Docker build
- ShinyApp inference service for deployment

## Quickstart
```bash
make setup
make download  # downloads and unzips the dataset
make prepare   # builds YOLO dataset + config.yaml
make train     # trains + logs to MLflow + exports ONNX
```
Customize `configs/default.yaml` and the CLI flags in `src/eo_dist/cli.py`.
# portfolio
