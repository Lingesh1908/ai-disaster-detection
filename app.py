import io
import json
import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as ReportLabImage,
)

# ---------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="AI Disaster Detection",
    page_icon="🌍",
    layout="wide",
)

APP_TITLE = "AI Disaster Detection"
MODEL_PATH = "best_disaster_model.keras"
LABELS_PATH = "disaster_classifier_5class_labels.json"
IMAGE_SIZE = 224
MAX_FRAMES = 24

DEFAULT_LABELS = ["earthquake", "fire", "flood", "landslide", "normal"]


# ---------------------------------------------------------------------
# Model and label loading
# ---------------------------------------------------------------------
@st.cache_data
def load_labels(labels_path: str):
    """Load class labels from JSON, or use the documented five-class order."""
    if not os.path.isfile(labels_path):
        return DEFAULT_LABELS

    with open(labels_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        labels = [str(item) for item in data]
    elif isinstance(data, dict):
        # Expected format: {"0": "earthquake", ...}
        try:
            labels = [str(data[str(i)]) for i in range(len(data))]
        except (KeyError, TypeError):
            # Also support a JSON dictionary whose keys are class names.
            labels = [str(value) for value in data.values()]
    else:
        raise ValueError("The labels JSON must contain a list or dictionary.")

    if not labels:
        raise ValueError("No class labels were found in the labels JSON.")
    return labels


@st.cache_resource
def load_disaster_model(model_path: str):
    """Load the configured model once per Streamlit process."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' was not found. "
            "Make sure it is committed in the same GitHub folder as app.py."
        )
    return load_model(model_path, compile=False)


def validate_model_and_labels(model, labels):
    output_shape = model.output_shape
    if isinstance(output_shape, list):
        raise ValueError("This app expects a single-output classification model.")

    class_count = output_shape[-1]
    if class_count is not None and int(class_count) != len(labels):
        raise ValueError(
            f"The model outputs {class_count} classes, but the labels file "
            f"contains {len(labels)} labels. Check the model/labels pairing."
        )


# ---------------------------------------------------------------------
# Video processing and inference
# ---------------------------------------------------------------------
def sample_video_frames(video_path: str, max_frames: int = MAX_FRAMES):
    """Sample frames across the full video and resize to model input size."""
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError("OpenCV could not read this video file.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

    if total_frames <= 0:
        capture.release()
        raise ValueError("The uploaded video contains no readable frames.")

    frame_indices = np.linspace(
        0, max(total_frames - 1, 0), num=min(max_frames, total_frames), dtype=int
    )
    sampled_frames = []
    sampled_times = []
    sampled_images = []

    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame_bgr = capture.read()
        if not success or frame_bgr is None:
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(frame_rgb, (IMAGE_SIZE, IMAGE_SIZE))
        sampled_frames.append(resized.astype(np.float32))
        sampled_images.append(frame_rgb)

        seconds = (float(frame_index) / fps) if fps > 0 else 0.0
        sampled_times.append(seconds)

    capture.release()

    if not sampled_frames:
        raise ValueError("No frames could be extracted from the uploaded video.")

    # Keep pixel values in 0..255 to match the existing app's preprocessing.
    batch = np.stack(sampled_frames, axis=0)
    return batch, sampled_times, sampled_images, total_frames, fps


def normalize_predictions(raw_predictions):
    """Convert model output to per-class probabilities when possible."""
    predictions = np.asarray(raw_predictions, dtype=np.float32)
    if predictions.ndim == 2:
        predictions = predictions[0]
    predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)

    # If outputs do not resemble probabilities, apply softmax.
    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(float(np.sum(predictions)), 1.0, atol=0.05)
    ):
        shifted = predictions - np.max(predictions)
        exp_values = np.exp(shifted)
        total = float(np.sum(exp_values))
        predictions = exp_values / total if total > 0 else np.ones_like(exp_values) / len(exp_values)
    else:
        total = float(np.sum(predictions))
        if total > 0:
            predictions = predictions / total

    return predictions


def analyze_video(model, labels, video_path: str):
    frames, times, original_images, total_frames, fps = sample_video_frames(video_path)

    predictions = model.predict(frames, verbose=0)
    predictions = np.asarray(predictions)

    if predictions.ndim != 2:
        raise ValueError(
            "The model returned an unexpected prediction shape. "
            "Expected one prediction vector per frame."
        )
    if predictions.shape[0] != len(frames):
        raise ValueError("The model output count does not match the sampled frame count.")
    if predictions.shape[1] != len(labels):
        raise ValueError(
            f"The model returned {predictions.shape[1]} classes, but "
            f"{len(labels)} labels are configured."
        )

    # Normalize each frame's output consistently.
    frame_probabilities = np.stack(
        [normalize_predictions(row) for row in predictions], axis=0
    )

    frame_classes = np.argmax(frame_probabilities, axis=1)
    frame_vote_share = np.bincount(
        frame_classes, minlength=len(labels)
    ).astype(np.float32)
    frame_vote_share /= max(len(frame_classes), 1)

    mean_probabilities = np.mean(frame_probabilities, axis=0)
    # Blend average model confidence and the share of frames voting for each class.
    final_probabilities = 0.70 * mean_probabilities + 0.30 * frame_vote_share
    final_probabilities /= max(float(np.sum(final_probabilities)), 1e-12)

    best_index = int(np.argmax(final_probabilities))
    frame_records = []
    for i, probs in enumerate(frame_probabilities):
        predicted_index = int(np.argmax(probs))
        frame_records.append(
            {
                "Frame": i + 1,
                "Time (s)": round(float(times[i]), 2),
                "Prediction": labels[predicted_index],
                "Confidence (%)": round(float(probs[predicted_index]) * 100, 2),
            }
        )

    return {
        "prediction": labels[best_index],
        "confidence": float(final_probabilities[best_index]),
        "probabilities": final_probabilities,
        "frame_probabilities": frame_probabilities,
        "frame_records": frame_records,
        "sampled_times": times,
        "sampled_images": original_images,
        "total_frames": total_frames,
        "fps": fps,
        "sample_count": len(frames),
    }


# ---------------------------------------------------------------------
# PDF report generation
# ---------------------------------------------------------------------
def create_pdf_report(filename: str, result: dict, labels: list[str]) -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42,
    )
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("AI Disaster Detection Report", styles["Title"]))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        )
    )
    story.append(Paragraph(f"Video file: {filename}", styles["Normal"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Overall result", styles["Heading2"]))
    story.append(
        Paragraph(
            f"<b>Predicted class:</b> {result['prediction'].title()}<br/>"
            f"<b>Confidence score:</b> {result['confidence'] * 100:.2f}%",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    story.append(Paragraph("Class probability summary", styles["Heading2"]))
    probability_rows = [["Class", "Score (%)"]]
    order = np.argsort(result["probabilities"])[::-1]
    for index in order:
        probability_rows.append(
            [labels[int(index)].title(), f"{result['probabilities'][index] * 100:.2f}%"]
        )

    probability_table = Table(probability_rows, colWidths=[300, 120], repeatRows=1)
    probability_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#234A73")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F8")]),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(probability_table)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Video sampling details", styles["Heading2"]))
    duration = (
        result["total_frames"] / result["fps"] if result["fps"] > 0 else None
    )
    details = [
        ["Sampled frames", str(result["sample_count"])],
        ["Total video frames", str(result["total_frames"])],
        ["Frame rate (FPS)", f"{result['fps']:.2f}" if result["fps"] > 0 else "Unknown"],
        ["Duration", f"{duration:.2f} seconds" if duration is not None else "Unknown"],
    ]
    details_table = Table([["Metric", "Value"]] + details, colWidths=[210, 210], repeatRows=1)
    details_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#234A73")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(details_table)
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Note: This is an AI model prediction, not a verified emergency assessment. "
            "Use local emergency services and trusted official alerts for real-world decisions.",
            styles["Italic"],
        )
    )

    document.build(story)
    return buffer.getvalue()


# ---------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------
st.title("🌍 AI Disaster Detection")
st.write(
    "Upload a video to estimate whether the sampled frames show earthquake, fire, "
    "flood, landslide, or normal activity."
)

st.info(f"Configured model: `{MODEL_PATH}`")

if not os.path.isfile(MODEL_PATH):
    st.error(
        f"The model file `{MODEL_PATH}` is missing. Add it to the same GitHub "
        "directory as `app.py`, then reboot the Streamlit app."
    )
    st.stop()

try:
    labels = load_labels(LABELS_PATH)
    model = load_disaster_model(MODEL_PATH)
    validate_model_and_labels(model, labels)
except Exception as exc:
    st.error(f"Could not initialize the disaster detection model: {exc}")
    st.stop()

st.success("Model loaded and ready.")

uploaded_video = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi", "mkv", "mpeg", "mpg"],
    help="For a reliable demo, use a short video with visible scenes.",
)

if uploaded_video is not None:
    st.video(uploaded_video)

    if st.button("🔎 Analyze Video", type="primary"):
        temporary_path = None
        try:
            suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded_video.getvalue())
                temporary_path = temp_file.name

            with st.spinner("Sampling video frames and running inference..."):
                result = analyze_video(model, labels, temporary_path)

            st.divider()
            st.subheader("Analysis result")

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Predicted class", result["prediction"].title())
            metric_col2.metric("Confidence score", f"{result['confidence'] * 100:.2f}%")
            metric_col3.metric("Frames analyzed", result["sample_count"])

            st.caption(
                "The confidence score is the model's aggregated score for its predicted "
                "class; it is not a guarantee that the prediction is correct."
            )

            st.subheader("Class scores")
            score_frame = (
                __import__("pandas")
                .DataFrame(
                    {
                        "Class": [label.title() for label in labels],
                        "Score (%)": result["probabilities"] * 100,
                    }
                )
                .sort_values("Score (%)", ascending=False)
                .reset_index(drop=True)
            )
            st.dataframe(
                score_frame.style.format({"Score (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )

            figure, axis = plt.subplots(figsize=(9, 4))
            axis.bar(score_frame["Class"], score_frame["Score (%)"])
            axis.set_ylabel("Score (%)")
            axis.set_ylim(0, 100)
            axis.set_title("Aggregated class scores")
            axis.tick_params(axis="x", rotation=20)
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

            st.subheader("Frame-by-frame predictions")
            import pandas as pd
            st.dataframe(
                pd.DataFrame(result["frame_records"]),
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("View sampled video frames"):
                columns = st.columns(4)
                for i, image_rgb in enumerate(result["sampled_images"]):
                    with columns[i % 4]:
                        st.image(
                            image_rgb,
                            caption=f"Sample {i + 1} · {result['sampled_times'][i]:.2f}s",
                            use_container_width=True,
                        )

            report_bytes = create_pdf_report(
                uploaded_video.name, result, labels
            )
            st.download_button(
                label="📄 Download PDF Report",
                data=report_bytes,
                file_name="disaster_detection_report.pdf",
                mime="application/pdf",
            )

        except Exception as exc:
            st.error(f"Video analysis failed: {exc}")
            st.info(
                "Check that the uploaded video is readable and that the model "
                "uses 224×224 RGB frames with pixel values in the 0–255 range."
            )
        finally:
            if temporary_path and os.path.exists(temporary_path):
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass
else:
    st.caption("Choose a video file above to begin analysis.")

st.divider()
st.caption(
    "Demo application only. Predictions may be wrong; do not use this tool as "
    "the sole basis for emergency or safety-critical decisions."
)
