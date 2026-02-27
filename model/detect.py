import argparse
import csv
from pathlib import Path
from collections import Counter

import cv2
def get_severity(conf):
    if conf >= 0.85:
        return "HIGH"
    elif conf >= 0.6:
        return "MEDIUM"
    elif conf >= 0.4:
        return "LOW"
    else:
        return "IGNORE"

# ---------------- PATHS ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "results"
DETECTED_DIR = RESULTS_DIR / "detected_images"
REPORTS_DIR = PROJECT_ROOT / "reports"
SUMMARY_CSV = REPORTS_DIR / "summary.csv"

# 🔥 Correct trained weights path
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "train5" / "weights" / "best.pt"


# ---------------- UTILS ----------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def write_metrics_csv(inspection_csv: Path, results):
    ensure_dir(inspection_csv.parent)
    with open(inspection_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "conf", "xmin", "ymin", "xmax", "ymax"])

        for r in results:
            img_path = r.path
            boxes = r.boxes
            if boxes is None:
                continue

            for b in boxes:
                xyxy = b.xyxy[0].tolist()  # [xmin, ymin, xmax, ymax]
                conf = float(b.conf[0]) if b.conf is not None else 0.0
                cls_idx = int(b.cls[0]) if b.cls is not None else -1

                w.writerow([img_path, cls_idx, f"{conf:.4f}"] + [f"{v:.1f}" for v in xyxy])


# ---------------- BACKEND FUNCTION (Option-B FINAL) ----------------
def detect_defects(image_path, weights_path=None, conf=0.5, iou=0.45):
    from ultralytics import YOLO

    if weights_path is None:
        weights_path = str(Path(__file__).resolve().parent / "best.pt")

    ensure_dir(DETECTED_DIR)
    ensure_dir(REPORTS_DIR)

    model = YOLO(weights_path)

    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        project=str(RESULTS_DIR),
        name="detected_images",
        save=True,
        exist_ok=True,
        verbose=False,
    )

    r = results[0]
    boxes = r.boxes
    class_names = model.names

    defect_list = []
    defect_counts = Counter()
    severity_counts = Counter()

    if boxes is not None:
        for b in boxes:
            cls_idx = int(b.cls[0])
            conf_val = float(b.conf[0])
            label = class_names[cls_idx]

            severity = get_severity(conf_val)

            if severity == "IGNORE":
                continue

            defect_list.append({
                "defect_type": label,
                "confidence": round(conf_val, 3),
                "severity": severity
            })

            defect_counts[label] += 1
            severity_counts[severity] += 1

    # -------- BUSINESS RULES --------
    if len(defect_list) == 0:
        status = "PASS"
        overall_severity = "NONE"
    else:
        overall_severity = (
            "HIGH" if "HIGH" in severity_counts else
            "MEDIUM" if "MEDIUM" in severity_counts else
            "LOW"
        )

        # Rule: FAIL if any MEDIUM or HIGH defect
        if overall_severity in ["MEDIUM", "HIGH"]:
            status = "FAIL"
        else:
            status = "PASS"

    output_image_path = str(DETECTED_DIR / Path(image_path).name)

    summary = (
        f"Status: {status} | "
        f"Overall Severity: {overall_severity} | "
        f"Total Defects: {len(defect_list)} | "
        + ", ".join([f"{k}: {v}" for k, v in defect_counts.items()])
    )

    # -------- WRITE TO inspection.csv --------
    inspection_csv = REPORTS_DIR / "inspection.csv"
    write_header = not inspection_csv.exists()

    with open(inspection_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow([
                "image",
                "total_defects",
                "overall_severity",
                "status",
                "defect_type",
                "confidence",
                "severity"
            ])

        if len(defect_list) == 0:
            writer.writerow([
                image_path, 0, overall_severity, status, "", "", ""
            ])
        else:
            for d in defect_list:
                writer.writerow([
                    image_path,
                    len(defect_list),
                    overall_severity,
                    status,
                    d["defect_type"],
                    d["confidence"],
                    d["severity"]
                ])

    return {
        "input_image": image_path,
        "output_image": output_image_path,
        "total_defects": len(defect_list),
        "defect_counts": dict(defect_counts),
        "severity_counts": dict(severity_counts),
        "overall_severity": overall_severity,
        "defects": defect_list,
        "status": status,
        "summary": summary
    }

# ---------------- CLI MODE ----------------
def cli_main():
    ap = argparse.ArgumentParser(description="Run detection using trained YOLO weights")
    ap.add_argument("--weights", type=str, default=str(Path(__file__).resolve().parent / "best.pt"))
    ap.add_argument("--source", type=str, default=str(Path(__file__).resolve().parents[1] / "dataset" / "test" / "images"))
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.45)
    args = ap.parse_args()

    source_path = Path(args.source)

    image_paths = []
    if source_path.is_dir():
        image_paths = list(source_path.glob("*.jpg")) + list(source_path.glob("*.png"))
    else:
        image_paths = [source_path]

    summary_rows = []
    all_results = []

    for img_path in image_paths:
        result = detect_defects(
            image_path=str(img_path),
            weights_path=args.weights,
            conf=args.conf,
            iou=args.iou,
        )

        all_results.append(result)

        image_name = Path(result["input_image"]).name
        defect_counts = result["defect_counts"]
        total_defects = result["total_defects"]
        status = result["status"]

        summary_rows.append([
            image_name,
            total_defects,
            defect_counts.get("open_circuit", 0),
            defect_counts.get("mouse_bite", 0),
            status
        ])

    # -------- write summary.csv --------
    ensure_dir(REPORTS_DIR)

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_name",
            "total_defects",
            "open_circuit",
            "mouse_bite",
            "status"
        ])
        writer.writerows(summary_rows)

    print(f"\nSummary written to: {SUMMARY_CSV}")

    # -------- optional: print last result --------
    if all_results:
        print("\n=== BACKEND DETECTION RESULT ===")
        print(all_results[-1])




# ---------------- QUICK BACKEND TEST ----------------
def _test_backend():
    
    test_image = str(PROJECT_ROOT / "dataset" / "test" / "images" / "oc.jpg")

    if not Path(test_image).exists():
        print("❌ Test image not found at:", test_image)
        return

    result = detect_defects(test_image)

    print("\n=== BACKEND DETECTION RESULT ===")
    print(result)


# ---------------- MAIN ----------------
if __name__ == "__main__":
    cli_main()
    # Uncomment this line ONLY when testing backend mode
    #_test_backend()
