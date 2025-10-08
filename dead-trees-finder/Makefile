.PHONY: setup prepare train api docker clean download

PY ?= python3.11
VENV := .yolo_seg_dist
PYBIN := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
PRECOMMIT := $(VENV)/bin/pre-commit
UVICORN := $(VENV)/bin/uvicorn

DATA_DIR := data
ZIP_DIR  := $(DATA_DIR)/zips
RAW_DIR  := $(DATA_DIR)/raw
MODEL_DIR := model

setup:
	$(PY) -m venv $(VENV)
	$(PYBIN) -m pip install --upgrade pip setuptools wheel
	$(PIP) install -e .
	$(PIP) install -r requirements.txt
	@if [ ! -d .git ]; then git init; fi
	$(PRECOMMIT) install

download:
	@mkdir -p $(ZIP_DIR)
	@mkdir -p $(RAW_DIR)
	@set -e; 
	cd $(ZIP_DIR)
	
	wget -O $(DATA_DIR)/metadata.csv "https://zenodo.org/records/14884819/files/metadata.csv";
	wget -O $(ZIP_DIR)/test.zip "https://zenodo.org/records/14884819/files/test.zip";
	wget -O $(ZIP_DIR)/validation.zip "https://zenodo.org/records/14884819/files/validation.zip";
	wget -O $(ZIP_DIR)/train.zip "https://zenodo.org/records/14884819/files/train.zip";
	
	@echo "Downloads complete -> $(ZIP_DIR)"
	
	unzip -q -o $(ZIP_DIR)/test.zip -d $(RAW_DIR);
	unzip -q -o $(ZIP_DIR)/validation.zip -d $(RAW_DIR);
	unzip -q -o $(ZIP_DIR)/train.zip -d $(RAW_DIR);
	
	rm $(ZIP_DIR)/test.zip;
	rm $(ZIP_DIR)/validation.zip;
	rm $(ZIP_DIR)/train.zip;
	
	@echo "Unzip complete -> $(RAW_DIR)"


prepare:
	$(PYBIN) -m eo_dist.cli prepare --cfg-path configs/default.yaml

train:
	@mkdir -p $(MODEL_DIR)
	$(PYBIN) -m eo_dist.cli train --cfg-path configs/default.yaml

test:
	@mkdir -p $(MODEL_DIR)
	$(PYBIN) -m eo_dist.cli test --cfg-path configs/default.yaml
	
api:
	$(UVICORN) app.main:app --reload

docker:
	docker build -t eo-dist-yolo:latest .
	docker run -p 8000:8000 -v $(PWD)/outputs:/app/outputs eo-dist-yolo:latest

clean:
	rm -rf $(VENV)
