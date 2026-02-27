import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_preprocess(args):
    mod = ROOT / "preprocessing" / "preprocess.py"
    cmd = [sys.executable, str(mod), "--input-dir", args.input_dir, "--output-dir", args.output_dir, "--image-size", str(args.image_size), "--denoise", args.denoise]
    subprocess.run(cmd, check=False)


def run_train(args):
    mod = ROOT / "model" / "train.py"
    cmd = [sys.executable, str(mod), "--weights", args.weights or "", "--imgsz", str(args.imgsz), "--epochs", str(args.epochs), "--batch", str(args.batch), "--device", args.device, "--name", args.name]
    subprocess.run([c for c in cmd if c != ""], check=False)


def run_detect(args):
    mod = ROOT / "model" / "detect.py"
    cmd = [sys.executable, str(mod), "--weights", args.weights, "--source", args.source, "--conf", str(args.conf), "--iou", str(args.iou)]
    subprocess.run(cmd, check=False)


def run_report(args):
    mod = ROOT / "reports" / "report_generator.py"
    cmd = [sys.executable, str(mod), "--input-csv", args.input_csv, "--output-pdf", args.output_pdf]
    subprocess.run(cmd, check=False)


def run_app(args):
    app = ROOT / "app" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def cli_main():
    ap = argparse.ArgumentParser(description="PCB Fault Detection Project Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preprocess", help="Preprocess images")
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--image-size", type=int, default=640)
    p.add_argument("--denoise", choices=["none", "median", "bilateral", "nlmeans"], default="none")
    p.set_defaults(func=run_preprocess)

    t = sub.add_parser("train", help="Train YOLO model")
    t.add_argument("--weights", default=None)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device", default="")
    t.add_argument("--name", default="train")
    t.set_defaults(func=run_train)

    d = sub.add_parser("detect", help="Run detection")
    d.add_argument("--weights", default=str(ROOT / "model" / "best.pt"))
    d.add_argument("--source", default=str(ROOT / "dataset" / "test" / "images"))
    d.add_argument("--conf", type=float, default=0.25)
    d.add_argument("--iou", type=float, default=0.45)
    d.set_defaults(func=run_detect)

    r = sub.add_parser("report", help="Generate report PDF")
    r.add_argument("--input-csv", default=str(ROOT / "reports" / "inspection.csv"))
    r.add_argument("--output-pdf", default=str(ROOT / "reports" / "final_report.pdf"))
    r.set_defaults(func=run_report)

    a = sub.add_parser("app", help="Launch Streamlit app")
    a.set_defaults(func=run_app)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    cli_main()
