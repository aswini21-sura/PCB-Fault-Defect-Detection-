import argparse
import csv
from collections import Counter
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
CM_PATH = RESULTS_DIR / "confusion_matrix.png"


def read_inspection_csv(csv_path: Path):
    rows = []
    if not csv_path.exists():
        return rows
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows


def build_summary(rows):
    total_images = len(set(r["image"] for r in rows)) if rows else 0
    total_detections = len(rows)
    by_class = Counter(r["class"] for r in rows)
    return total_images, total_detections, by_class


def make_pdf(input_csv: Path, output_pdf: Path):
    data_rows = read_inspection_csv(input_csv)
    total_images, total_detections, by_class = build_summary(data_rows)

    doc = SimpleDocTemplate(str(output_pdf), pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("PCB Fault Detection Report", styles["Title"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph(f"Images processed: {total_images}", styles["Normal"]))
    story.append(Paragraph(f"Total detections: {total_detections}", styles["Normal"]))
    story.append(Spacer(1, 12))

    # Class summary table
    if by_class:
        table_data = [["Class", "Count"]] + [[str(cls), str(cnt)] for cls, cnt in by_class.items()]
        tbl = Table(table_data, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.grey),
            ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),
            ('ALIGN',(0,0),(-1,-1),'LEFT'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0,0), (-1,0), 6),
            ('GRID', (0,0), (-1,-1), 0.25, colors.black),
        ]))
        story.append(Paragraph("Detections by Class", styles["Heading2"]))
        story.append(tbl)
        story.append(Spacer(1, 12))

    # Confusion matrix image if present
    if CM_PATH.exists():
        story.append(Paragraph("Confusion Matrix", styles["Heading2"]))
        story.append(Image(str(CM_PATH), width=400, height=300))
        story.append(Spacer(1, 12))

    # Detailed detections table (optional, limited rows for readability)
    if data_rows:
        story.append(Paragraph("Sample Detections", styles["Heading2"]))
        sample = data_rows[:50]
        table_data = [["image","class","conf","xmin","ymin","xmax","ymax"]] + [
            [row.get("image",""), row.get("class",""), row.get("conf",""), row.get("xmin",""), row.get("ymin",""), row.get("xmax",""), row.get("ymax","")]
            for row in sample
        ]
        tbl = Table(table_data, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.grey),
            ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),
            ('ALIGN',(0,0),(-1,-1),'LEFT'),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('GRID', (0,0), (-1,-1), 0.25, colors.black),
        ]))
        story.append(tbl)

    doc.build(story)
    print(f"Report written to: {output_pdf}")


def cli_main():
    ap = argparse.ArgumentParser(description="Generate PDF report from inspection.csv and confusion matrix")
    ap.add_argument("--input-csv", default=str(REPORTS_DIR / "inspection.csv"))
    ap.add_argument("--output-pdf", default=str(REPORTS_DIR / "final_report.pdf"))
    args = ap.parse_args()

    make_pdf(Path(args.input_csv), Path(args.output_pdf))


if __name__ == "__main__":
    cli_main()
