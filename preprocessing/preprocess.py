import argparse
import os
from pathlib import Path
from typing import Tuple

import cv2


def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def preprocess_image(img, size: int, denoise: str | None) -> "cv2.Mat":
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if denoise == "median":
        img = cv2.medianBlur(img, 3)
    elif denoise == "bilateral":
        img = cv2.bilateralFilter(img, 9, 75, 75)
    elif denoise == "nlmeans":
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        else:
            img = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    return img


def process_dir(input_dir: str, output_dir: str, image_size: int, denoise: str | None) -> None:
    ensure_dir(output_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    count = 0
    for root, _, files in os.walk(input_dir):
        rel = os.path.relpath(root, input_dir)
        out_root = os.path.join(output_dir, rel) if rel != "." else output_dir
        ensure_dir(out_root)
        for f in files:
            if os.path.splitext(f)[1].lower() not in exts:
                continue
            src = os.path.join(root, f)
            dst = os.path.join(out_root, f)
            img = cv2.imread(src)
            if img is None:
                continue
            img = preprocess_image(img, image_size, denoise)
            cv2.imwrite(dst, img)
            count += 1
    print(f"Processed {count} images -> {output_dir}")


def cli_main():
    ap = argparse.ArgumentParser(description="Resize and denoise PCB dataset images")
    ap.add_argument("--input-dir", required=True, help="Source images directory")
    ap.add_argument("--output-dir", required=True, help="Destination directory")
    ap.add_argument("--image-size", type=int, default=640, help="Square size for resizing")
    ap.add_argument("--denoise", choices=["median", "bilateral", "nlmeans", "none"], default="none")
    args = ap.parse_args()

    denoise = None if args.denoise == "none" else args.denoise
    process_dir(args.input_dir, args.output_dir, args.image_size, denoise)


if __name__ == "__main__":
    cli_main()
