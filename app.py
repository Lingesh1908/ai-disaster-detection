import io
import json
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "disaster_classifier_5class.keras"
LABELS_PATH = APP_DIR / "disaster_classifier_5class_labels.json"
IMAGE_SIZE = (224, 224)
MAX_FRAMES = 12

st.set_page_config(page_title="AI Disaster Video Classifier", page_icon="🌍", layout="wide")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. Add your trained .keras model "
            "to the same folder as app.py."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def load_labels():
    default_labels = ["earthquake", "fire", "flood", "landslide", "normal"]
    if LABELS_PATH.exists():
        try:
            data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return [str(x) for x in data]
            if isinstance(data, dict):
                # Supports {"0": "earthquake", ...} and {"class_names": [...]}
                if isinstance(data.get("class_names"), list):
                    return [str(x) for x in data["class_names"]]
                return [str(data[k]) for k in sorted(data, key=lambda x: int(x) if str(x).isdigit() else str(x))]
        except Exception:
            pass
    return default_labels


def sample_video_frames(video_bytes, max_frames=MAX_FRAMES):
    temp_path = None
    frames = []
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_bytes)
            temp_path = tmp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("Could not open this video. Try an MP4, MOV, or AVI file.")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            # Sequential fallback for videos with missing frame-count metadata.
            sampled_indices = None
        else:
            count = min(max_frames, total)
            sampled_indices = np.linspace(0, total - 1, count, dtype=int)

        if sampled_indices is not None:
            for idx in sampled_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append((int(idx), rgb))
        else:
            idx = 0
            stride = 10
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append((idx, rgb))
                idx += 1
        cap.release()
    finally:
        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink(missing_ok=True)

    if not frames:
        raise ValueError("No readable frames were found in this video.")
    return frames


def predict_frames(model, frames, labels):
    # The saved model includes its own preprocessing layer: keep pixel values in 0–255.
    batch = np.stack([
        cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        for _, frame in frames
    ])
    output = np.asarray(model.predict(batch, verbose=0))
    if output.ndim == 1:
        output = output.reshape(1, -1)
    # If outputs do not look like probabilities, convert logits to probabilities.
    row_sums = output.sum(axis=1)
    if (output.min() < 0) or (output.max() > 1) or not np.allclose(row_sums, 1, atol=1e-2):
        output = tf.nn.softmax(output, axis=-1).numpy()

    usable_labels = labels[:output.shape[1]]
    if len(usable_labels) < output.shape[1]:
        usable_labels += [f"class_{i}" for i in range(len(usable_labels), output.shape[1])]

    results = []
    for (frame_idx, frame), probs in zip(frames, output):
        pred_idx = int(np.argmax(probs))
        results.append({
            "frame": frame_idx,
            "image": frame,
            "prediction": usable_labels[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": probs,
        })
    return results, usable_labels


def create_pdf(results, labels, video_name):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AI Disaster Video Classification Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"<b>Video:</b> {video_name}", styles["Normal"]),
        Paragraph(f"<b>Frames analyzed:</b> {len(results)}", styles["Normal"]),
        Spacer(1, 12),
    ]

    counts = {}
    for r in results:
        counts[r["prediction"]] = counts.get(r["prediction"], 0) + 1
    dominant = max(counts, key=counts.get)
    story.append(Paragraph(f"<b>Most frequent frame prediction:</b> {dominant}", styles["Heading2"]))
    story.append(Spacer(1, 8))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(list(counts.keys()), list(counts.values()))
    ax.set_title("Predictions across sampled frames")
    ax.set_ylabel("Number of frames")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    chart_buffer = io.BytesIO()
    fig.savefig(chart_buffer, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    chart_buffer.seek(0)
    story.append(RLImage(chart_buffer, width=470, height=215))
    story.append(Spacer(1, 12))

    table_data = [["Frame", "Prediction", "Confidence"]]
    for r in results:
        table_data.append([str(r["frame"]), r["prediction"], f'{r["confidence"]:.1%}'])
    table = Table(table_data, repeatRows=1, colWidths=[80, 220, 100])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183153")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F8")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Note: This is an AI-assisted classification of sampled video frames, not a verified "
        "emergency assessment. Confirm any real-world danger through trusted authorities.",
        styles["Italic"]
    ))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


st.title("🌍 AI Disaster Video Classifier")
st.write(
    "Upload a short video to classify sampled frames into **earthquake, fire, flood, "
    "landslide, or normal**. This demo uses your trained EfficientNet-based model."
)

with st.expander("Before using the app"):
    st.write(
        "Place `disaster_classifier_5class.keras` and "
        "`disaster_classifier_5class_labels.json` beside `app.py`. "
        "The model file is not included in this starter ZIP because it is your trained model."
    )

uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "m4v"])

if uploaded is not None:
    st.video(uploaded)
    if st.button("Analyze video", type="primary"):
        try:
            with st.spinner("Loading model and analyzing sampled frames…"):
                model = load_model()
                labels = load_labels()
                sampled = sample_video_frames(uploaded.getvalue())
                results, labels = predict_frames(model, sampled, labels)

            counts = {}
            for r in results:
                counts[r["prediction"]] = counts.get(r["prediction"], 0) + 1
            dominant = max(counts, key=counts.get)
            mean_conf = float(np.mean([r["confidence"] for r in results]))

            st.subheader("Analysis summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Most frequent prediction", dominant.title())
            c2.metric("Frames analyzed", len(results))
            c3.metric("Mean top-class confidence", f"{mean_conf:.1%}")

            left, right = st.columns([1, 1])
            with left:
                st.subheader("Frame prediction counts")
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(list(counts.keys()), list(counts.values()))
                ax.set_ylabel("Frames")
                ax.tick_params(axis="x", rotation=25)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with right:
                st.subheader("Frame-by-frame results")
                st.dataframe(
                    [{
                        "Frame index": r["frame"],
                        "Prediction": r["prediction"],
                        "Confidence": f'{r["confidence"]:.1%}',
                    } for r in results],
                    use_container_width=True,
                    hide_index=True,
                )

            st.subheader("Sampled frames")
            columns = st.columns(4)
            for i, r in enumerate(results):
                with columns[i % 4]:
                    st.image(
                        r["image"],
                        caption=f'Frame {r["frame"]}: {r["prediction"]} ({r["confidence"]:.1%})',
                        use_container_width=True,
                    )

            pdf_bytes = create_pdf(results, labels, uploaded.name)
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name="disaster_video_report.pdf",
                mime="application/pdf",
            )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.info(
                "Check that the model and labels files are present, the model expects 224×224 "
                "RGB frames, and the uploaded video is readable."
            )
else:
    st.info("Upload a video to begin.")
