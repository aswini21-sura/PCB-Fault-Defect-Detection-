# PCB Fault Detection (YOLO)

This project is organized for object detection using YOLO (Ultralytics) with a clean pipeline: preprocessing, training, detection, reporting, and an optional Streamlit app.

## Structure

```
PCB_Fault_Detection/
├── dataset/
│   ├── train/{images,labels}
│   ├── val/{images,labels}
│   └── test/{images,labels}
├── annotations/
│   ├── class_names.txt
│   └── notes.txt
├── preprocessing/{preprocess.py,augment.py}
├── model/{data.yaml,train.py,detect.py,best.pt}
├── results/{detected_images/,metrics.txt,confusion_matrix.png}
├── reports/{report_generator.py,inspection.csv,final_report.pdf}
├── app/{app.py,requirements.txt}
├── utils/helper.py
├── main.py
└── README.md
```

YOLO labels use normalized format per line: `class x_center y_center width height` in `[0,1]` relative coordinates.

## Setup (Windows PowerShell)

```powershell
# 1) Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Install app/runtime dependencies for YOLO + Streamlit
pip install -r app\requirements.txt
```

## Prepare Data
- Put training images in `dataset/train/images` and YOLO labels in `dataset/train/labels`.
- Do the same for `val/` and optionally `test/`.
- Edit `annotations/class_names.txt` with one class per line.

Optional preprocessing/augmentation:
```powershell
# Resize + denoise
python main.py preprocess --input-dir dataset\train\images --output-dir dataset\train\images --image-size 640 --denoise none

# Simple augmentation (creates augmented images + labels)
python preprocessing\augment.py --input-dir dataset\train\images --labels-dir dataset\train\labels --output-dir dataset\train\images_aug --copies 1 --flip-prob 0.5 --brightness 0.2 --contrast 0.2
```

## Train
`model/data.yaml` defines dataset paths; `model/train.py` auto-fills `names` and `nc` from `annotations/class_names.txt`.

```powershell
python model\train.py --weights yolov8n.pt --imgsz 640 --epochs 50 --batch 16 --device 0 --name train
# After training, best weights are copied to model\best.pt
```

## Detect
```powershell
python model\detect.py --weights model\best.pt --source dataset\test\images --conf 0.25 --iou 0.45
# Annotated outputs go to results\detected_images\
# Metrics summary: results\metrics.txt; detailed CSV: reports\inspection.csv
```

## Reports
```powershell
python reports\report_generator.py --input-csv reports\inspection.csv --output-pdf reports\final_report.pdf
```

## Streamlit App
```powershell
streamlit run app\app.py
```

## Notes
- If CUDA is available, pass `--device 0` during training; otherwise omit for CPU.
- Adjust `imgsz`, `epochs`, and `batch` to fit GPU memory.
- If you add classes, update `annotations/class_names.txt` before training.
