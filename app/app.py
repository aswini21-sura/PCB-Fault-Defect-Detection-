# ========================= app/app.py =========================
import io
import sys
from pathlib import Path
from PIL import Image

import cv2
import numpy as np
import streamlit as st
import pandas as pd
from io import StringIO, BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image as RLImage, Spacer
from reportlab.lib import colors
from reportlab.lib.units import cm

# ---------------- FIX PYTHON PATH ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

# 👇 Import backend logic
from model.detect import detect_defects

# ---------------- PATHS ----------------
MODEL_PATH = PROJECT_ROOT / "model" / "best.pt"
TEST_DIR = PROJECT_ROOT / "dataset" / "test" / "images"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
INSPECTION_CSV = REPORTS_DIR / "inspection.csv"

REPORTS_DIR.mkdir(exist_ok=True)

# ========================= PDF BUILDER =========================

def build_pdf_report(result, image_bgr):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # -------- Title --------
    elements.append(Paragraph("PCB Inspection Report", styles["Title"]))
    elements.append(Spacer(1, 12))

    # -------- Summary --------
    elements.append(Paragraph("Inspection Summary", styles["Heading2"]))
    elements.append(Paragraph(f"Status: {result['status']}", styles["Normal"]))
    elements.append(Paragraph(f"Overall Severity: {result.get('overall_severity', 'N/A')}", styles["Normal"]))
    elements.append(Paragraph(f"Total Defects: {result['total_defects']}", styles["Normal"]))
    elements.append(Paragraph(f"Defect Counts: {result['defect_counts']}", styles["Normal"]))
    elements.append(Spacer(1, 12))

    # -------- Defects Table --------
    if result["defects"]:
        elements.append(Paragraph("Detected Defects", styles["Heading2"]))

        table_data = [["Defect Type", "Confidence", "Severity"]]
        for d in result["defects"]:
            table_data.append([
                d["defect_type"],
                f"{d['confidence']:.3f}",
                d["severity"]
            ])

        table = Table(table_data, colWidths=[6 * cm, 4 * cm, 4 * cm])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ]))

        elements.append(table)
        elements.append(Spacer(1, 16))

    # -------- Image --------
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    img_buffer = BytesIO()
    img_pil.save(img_buffer, format="PNG")
    img_buffer.seek(0)

    elements.append(Paragraph("Annotated PCB Image", styles["Heading2"]))
    elements.append(Spacer(1, 8))

    rl_img = RLImage(img_buffer, width=14 * cm, height=10 * cm)
    elements.append(rl_img)

    # -------- Build PDF --------
    doc.build(elements)
    buffer.seek(0)
    return buffer

# ========================= STREAMLIT UI =========================

st.set_page_config(page_title="PCB Fault Detection", layout="wide")

st.title("🔍 PCB Fault Detection System (AI-Based)")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Upload PCB Image")
    up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"])

    st.subheader("📁 Or choose from test set")
    test_images = sorted(
        [p for p in TEST_DIR.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
    )
    choice = st.selectbox("Test images", ["(none)"] + [p.name for p in test_images])

with col2:
    st.subheader("⚙️ Detection Settings")
    conf = st.slider("Confidence Threshold", 0.05, 0.95, 0.7, 0.05)
    iou = st.slider("IoU Threshold", 0.05, 0.95, 0.45, 0.05)

# ---------------- LOAD IMAGE ----------------
img = None
img_name = None
img_path = None

if up is not None:
    file_bytes = np.asarray(bytearray(up.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_name = up.name

elif choice != "(none)":
    img = cv2.imread(str(TEST_DIR / choice))
    img_name = choice

# ---------------- RUN DETECTION ----------------
if img is not None:
    st.subheader("🧪 Inspection Results")

    temp_dir = RESULTS_DIR / "temp_inputs"
    temp_dir.mkdir(exist_ok=True)

    img_path = temp_dir / img_name
    cv2.imwrite(str(img_path), img)

    result = detect_defects(
        image_path=str(img_path),
        conf=conf,
        iou=iou
    )

    output_img_path = Path(result["output_image"])
    if output_img_path.exists():
        drawn = cv2.imread(str(output_img_path))
        st.image(
            cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB),
            caption=f"Detections for {img_name}",
            use_column_width=True
        )
    else:
        st.warning("⚠️ Output image not found. Detection may have failed.")
        drawn = img.copy()

    # -------- SUMMARY --------
    st.markdown("## 📊 Inspection Summary")

    colA, colB, colC, colD = st.columns(4)
    colA.metric("Status", result["status"])
    colB.metric("Overall Severity", result.get("overall_severity", "N/A"))
    colC.metric("Total Defects", result["total_defects"])
    colD.metric("Classes Found", len(result["defect_counts"]))

    st.markdown("### Defect Counts")
    st.json(result["defect_counts"])

    # -------- DEFECT TABLE --------
    st.markdown("### 🔍 Detected Defects")
    if result["defects"]:
        st.dataframe(result["defects"])
    else:
        st.success("No defects found 🎉")

    # -------- FINAL DECISION --------
    st.markdown("## 🧾 Final Decision")
    if result["status"] == "FAIL":
        st.error(result["summary"])
    else:
        st.success(result["summary"])

    # -------- PDF EXPORT --------
    st.subheader("⬇ Download Inspection Report (PDF)")

    pdf_buffer = build_pdf_report(result, drawn)

    st.download_button(
        label="📄 Download PDF Report for This Image",
        data=pdf_buffer,
        file_name=f"{Path(result['input_image']).stem}_inspection.pdf",
        mime="application/pdf"
    )

    # -------- CSV (GLOBAL) --------
    st.subheader("⬇ Download Full Inspection Report (CSV)")

    if INSPECTION_CSV.exists():
        with open(INSPECTION_CSV, "rb") as f:
            st.download_button(
                label="📥 Download inspection.csv",
                data=f,
                file_name="inspection.csv",
                mime="text/csv"
            )

    # -------- PER-IMAGE CSV --------
    st.subheader("⬇ Download This Inspection Only (CSV)")

    defects = result["defects"]

    if len(defects) > 0:
        df = pd.DataFrame(defects)
    else:
        df = pd.DataFrame([{
            "defect_type": "NONE",
            "confidence": 0.0,
            "severity": "NONE"
        }])

    df["input_image"] = Path(result["input_image"]).name
    df["status"] = result["status"]
    df["overall_severity"] = result.get("overall_severity", "UNKNOWN")
    df["total_defects"] = result["total_defects"]

    csv_buffer = StringIO()
    df.to_csv(csv_buffer, index=False)

    st.download_button(
        label="📥 Download CSV for This Image",
        data=csv_buffer.getvalue(),
        file_name=f"{Path(result['input_image']).stem}_inspection.csv",
        mime="text/csv"
    )

else:
    st.info("📌 Upload or select a PCB image to run detection.")
