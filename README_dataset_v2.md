# Saudi dress code model

Detects people with YOLOv8n, then checks each person for `[thobe, ghutra, igal]` (EfficientNet-B0 classifier).

## Setup (Anaconda Prompt)

```
conda env create -p .\env -f environment.yml
conda activate .\env
```

## Run

```
python try_model.py --source photo.jpg
python try_model.py --source my_photos_folder
python try_model.py --source camera
```

Annotated images are saved to `results\try\`. Press `q` to close the camera.
Options: `--conf` (person detection, default 0.35), `--threshold` (item present, default 0.5).

## Files

- `try_model.py` runs the model
- `models/merged_best.pt` is the trained classifier
- `yolov8n.pt` is the person detector
- `environment.yml` lists the packages
