import argparse
import os
from pathlib import Path
import random
import shutil

import cv2


EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def list_images(dir_path: str):
    for root, _, files in os.walk(dir_path):
        for f in files:
            if os.path.splitext(f)[1].lower() in EXTS:
                yield os.path.join(root, f)


def load_labels(label_path: str):
    if not os.path.exists(label_path):
        return []
    with open(label_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    labels = []
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        labels.append((cls, x, y, w, h))
    return labels


def save_labels(label_path: str, labels):
    if not labels:
        # Create empty file so detection/training expects it
        Path(label_path).parent.mkdir(parents=True, exist_ok=True)
        with open(label_path, "w", encoding="utf-8") as f:
            f.write("")
        return
    with open(label_path, "w", encoding="utf-8") as f:
        for cls, x, y, w, h in labels:
            f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def flip_horizontal_labels(labels):
    out = []
    for cls, x, y, w, h in labels:
        out.append((cls, 1.0 - x, y, w, h))
    return out


def adjust_brightness_contrast(img, brightness=0.0, contrast=0.0):
    beta = brightness * 255  # [-255, 255]
    alpha = 1.0 + contrast   # [0..2]
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return out


def augment_image(img, labels, do_flip: bool, brightness: float, contrast: float):
    if do_flip:
        img = cv2.flip(img, 1)
        labels = flip_horizontal_labels(labels)
    if abs(brightness) > 1e-6 or abs(contrast) > 1e-6:
        img = adjust_brightness_contrast(img, brightness, contrast)
    return img, labels


def cli_main():
    ap = argparse.ArgumentParser(description="Simple data augmentation for YOLO datasets")
    ap.add_argument("--input-dir", required=True, help="Images input dir (e.g., dataset/train/images)")
    ap.add_argument("--labels-dir", required=True, help="Labels dir (e.g., dataset/train/labels)")
    ap.add_argument("--output-dir", required=True, help="Output images dir")
    ap.add_argument("--copies", type=int, default=1, help="Augmented copies per image")
    ap.add_argument("--flip-prob", type=float, default=0.5, help="Probability of horizontal flip")
    ap.add_argument("--brightness", type=float, default=0.0, help="Additive brightness in [-1, 1]")
    ap.add_argument("--contrast", type=float, default=0.0, help="Relative contrast change in [-1, 1]")
    args = ap.parse_args()

    ensure_dir(args.output_dir)
    for img_path in list_images(args.input_dir):
        name = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(args.labels_dir, name + ".txt")
        labels = load_labels(lbl_path)
        img = cv2.imread(img_path)
        if img is None:
            continue
        for i in range(args.copies):
            do_flip = random.random() < args.flip_prob
            b = args.brightness * (random.random() * 2 - 1)
            c = args.contrast * (random.random() * 2 - 1)
            aug, lbls = augment_image(img.copy(), labels, do_flip, b, c)
            out_img = os.path.join(args.output_dir, f"{name}_aug{i}.jpg")
            out_lbl = os.path.join(os.path.dirname(args.labels_dir), os.path.basename(args.output_dir))
            ensure_dir(args.output_dir)
            cv2.imwrite(out_img, aug)
            # Save corresponding label file alongside labels dir, mirroring output images dirname
            out_lbl_dir = os.path.join(os.path.dirname(args.labels_dir), os.path.basename(args.output_dir).replace("images", "labels"))
            ensure_dir(out_lbl_dir)
            save_labels(os.path.join(out_lbl_dir, f"{name}_aug{i}.txt"), lbls)
    print("Augmentation complete.")


if __name__ == "__main__":
    cli_main()
