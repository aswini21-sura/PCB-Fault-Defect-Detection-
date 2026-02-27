import argparse
import glob
import os
import shutil
from pathlib import Path

import yaml


def read_class_names(path: str):
    names = []
    if not os.path.exists(path):
        raise FileNotFoundError(f"Class names file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            names.append(s)
    if not names:
        raise RuntimeError("No class names found in annotations/class_names.txt")
    return names


def load_base_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def find_latest_best(weights_dir: str = "runs/detect") -> str | None:
    run_dirs = sorted(glob.glob(os.path.join(weights_dir, "train*")))
    for d in reversed(run_dirs):
        candidate = os.path.join(d, "weights", "best.pt")
        if os.path.exists(candidate):
            return candidate
    return None


def train(args):
    from ultralytics import YOLO

    proj_root = Path(__file__).resolve().parents[1]
    model_dir = Path(__file__).resolve().parent

    class_file = proj_root / "annotations" / "class_names.txt"
    names = read_class_names(str(class_file))

    base_yaml = load_base_yaml(str(model_dir / "data.yaml"))
    base_yaml["names"] = names
    base_yaml["nc"] = len(names)
    auto_yaml_path = model_dir / "_data.auto.yaml"
    write_yaml(str(auto_yaml_path), base_yaml)

    weights = args.weights or "yolov8n.pt"
    yolo = YOLO(weights)

    yolo.train(
        data=str(auto_yaml_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name=args.name,
        exist_ok=True,
    )

    # Copy best.pt to model/best.pt
    best = find_latest_best("runs/detect")
    if best and os.path.exists(best):
        dst = model_dir / "best.pt"
        shutil.copy2(best, dst)
        print(f"Saved best weights to: {dst}")
    else:
        print("Warning: best.pt not found in runs. Check training output.")


def cli_main():
    ap = argparse.ArgumentParser(description="Train YOLO model for PCB defect detection")
    ap.add_argument("--weights", default=None, help="Pretrained weights (e.g., yolov8n.pt)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="CUDA device id like '0' or 'cpu'")
    ap.add_argument("--name", default="train", help="Run name under runs/detect")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    cli_main()
