
import io
import json
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")

from tensorflow.keras.models import load_model
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape


# =========================================================
# APP CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AI Disaster Detection",
    page_icon="🌍",
    layout="wide",
)

IMAGE_SIZE = 224
MAX_FRAMES = 24
LABELS_PATH = "disaster_classifier_5class_labels.json"

DEFAULT_LABELS = [
    "earthquake",
    "fire",
    "flood",
    "landslide",
    "normal",
]

# These files must exist in the GitHub repository.
# Models are loaded on demand, not all at once.
MODEL_OPTIONS = {
    "Original five-class model": "disaster_classifier_5class.keras",
    "Best disaster model": "best_disaster_model.keras",
    "Flood fine-tune — Stage 1": "flood_finetune_stage1_best.keras",
    "Flood fine-tune — Stage 2": "flood_finetune_stage2_best.keras",
    "Flood video adaptation — best": "flood_video_adapt_exp1_best.keras",
    "Flood video adaptation — trained best": (
        "flood_video_adapt_exp1_trained_best.keras"
    ),
}


# =========================================================
# LABELS
# =========================================================
def load_labels(path):
    if not os.path.exists(path):
        return DEFAULT_LABELS

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        labels = data

    elif isinstance(data, dict):
        if isinstance(data.get("class_names"), list):
            labels = data["class_names"]

        elif isinstance(data.get("labels"), list):
            labels = data["labels"]

        elif all(str(k).isdigit() for k in data):
            labels = [
                data[k]
                for k in sorted(data, key=lambda x: int(x))
            ]

        elif all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in data.values()
        ):
            labels = [
                k for k, v in sorted(
                    data.items(), key=lambda item: item[1]
                )
            ]

        else:
            raise ValueError("Unsupported labels JSON format.")

    else:
        raise ValueError("Unsupported labels JSON format.")

    labels = [str(x) for x in labels]

    if len(labels) != len(set(labels)):
        raise ValueError("The labels file contains duplicate class names.")

    return labels


# =========================================================
# MODEL LOADING
# =========================================================
@st.cache_resource(show_spinner="Loading selected model...")
def get_model(model_path):
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' is missing from the repository. "
            "Upload this .keras file to the same folder as app.py."
        )

    model = load_model(model_path, compile=False)

    if isinstance(model.input_shape, list):
        raise ValueError("This app expects a model with one image input.")

    if len(model.input_shape) != 4:
        raise ValueError(
            f"Expected image input (batch, height, width, channels); "
            f"received {model.input_shape}."
        )

    if model.input_shape[-1] != 3:
        raise ValueError("The model must accept three-channel RGB images.")

    if isinstance(model.output_shape, list):
        raise ValueError("This app expects a single model output.")

    labels = load_labels(LABELS_PATH)
    output_count = int(model.output_shape[-1])

    if len(labels) != output_count:
        raise ValueError(
            f"The model has {output_count} outputs but the labels "
            f"file contains {len(labels)} labels."
        )

    return model, labels


# =========================================================
# VIDEO FRAME EXTRACTION
# =========================================================
def extract_frames(video_bytes, suffix=".mp4"):
    frames = []
    timestamps = []
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as f:
            f.write(video_bytes)
            temp_path = f.name

        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            raise ValueError(
                "Could not open this video. Try MP4, MOV, AVI, or M4V."
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if total_frames <= 0:
            cap.release()
            raise ValueError("No readable frames were found.")

        indices = np.unique(
            np.linspace(
                0,
                total_frames - 1,
                min(MAX_FRAMES, total_frames),
                dtype=int,
            )
        )

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()

            if ok and frame is not None:
                frames.append(frame)
                timestamps.append(
                    float(index) / fps if fps > 0 else float(index)
                )

        cap.release()

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if not frames:
        raise ValueError("Could not extract usable frames from this video.")

    return frames, timestamps


# =========================================================
# PREPROCESSING AND PREDICTIONS
# =========================================================
def prepare_frames(frames):
    prepared = []

    for frame in frames:
        resized = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # Preserve raw 0-255 pixel values, as in the existing app.
        prepared.append(rgb.astype(np.float32))

    return np.stack(prepared, axis=0)


def output_to_probabilities(output):
    output = np.asarray(output, dtype=np.float64)

    if output.ndim == 1:
        output = output.reshape(1, -1)

    if not np.all(np.isfinite(output)):
        raise ValueError("The model returned invalid predictions.")

    already_probabilities = (
        np.all(output >= 0)
        and np.all(output <= 1)
        and np.allclose(
            output.sum(axis=1), 1.0, atol=1e-3
        )
    )

    if already_probabilities:
        return output

    shifted = output - np.max(output, axis=1, keepdims=True)
    exp_values = np.exp(shifted)

    return exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )


def aggregate_video_probabilities(frame_probs):
    mean_probs = np.mean(frame_probs, axis=0)

    frame_votes = np.argmax(frame_probs, axis=1)

    vote_share = np.bincount(
        frame_votes, minlength=frame_probs.shape[1]
    ).astype(np.float64)

    vote_share /= len(frame_votes)

    # Heuristic aggregation, not calibrated risk.
    combined = 0.7 * mean_probs + 0.3 * vote_share
    combined /= combined.sum()

    return mean_probs, vote_share, combined


# =========================================================
# PDF REPORT
# =========================================================
def make_pdf(
    video_name,
    model_name,
    labels,
    timestamps,
    frame_probs,
    video_probs,
):
    buffer = io.BytesIO()
    page_w, page_h = landscape(A4)

    pdf = canvas.Canvas(buffer, pagesize=(page_w, page_h))

    navy = colors.HexColor("#123B52")
    teal = colors.HexColor("#0E7490")
    pale = colors.HexColor("#EAF3F6")
    dark = colors.HexColor("#18212B")
    grey = colors.HexColor("#5D6B75")

    margin = 32
    predicted_idx = int(np.argmax(video_probs))
    predicted_label = labels[predicted_idx]

    pdf.setFillColor(colors.white)
    pdf.rect(0, 0, page_w, page_h, fill=1, stroke=0)

    pdf.setFillColor(navy)
    pdf.rect(0, page_h - 65, page_w, 65, fill=1, stroke=0)

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(margin, page_h - 32, "AI DISASTER DETECTION")

    pdf.setFont("Helvetica", 9)
    pdf.drawString(
        margin, page_h - 49,
        "VIDEO ANALYSIS REPORT",
    )

    pdf.setFillColor(dark)
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(
        margin, page_h - 94,
        f"Video: {video_name[:65]}",
    )

    pdf.setFont("Helvetica", 10)
    pdf.drawString(
        margin, page_h - 113,
        f"Selected model: {model_name}",
    )

    pdf.setFillColor(pale)
    pdf.roundRect(
        margin, page_h - 164, page_w - 2 * margin, 36,
        6, fill=1, stroke=0,
    )

    pdf.setFillColor(navy)
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(
        margin + 12, page_h - 150,
        f"Video-level prediction: {predicted_label.upper()}",
    )

    pdf.setFont("Helvetica", 10)
    pdf.drawRightString(
        page_w - margin - 12, page_h - 150,
        f"Combined score: {video_probs[predicted_idx] * 100:.1f}%",
    )

    y = page_h - 195

    pdf.setFillColor(dark)
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(margin, y, "Video-level class scores")
    y -= 23

    for i, label in enumerate(labels):
        score = float(video_probs[i]) * 100

        pdf.setFont("Helvetica", 10)
        pdf.setFillColor(dark)
        pdf.drawString(margin, y + 3, label.capitalize())

        bar_x = margin + 125
        bar_w = 300
        bar_h = 12

        pdf.setFillColor(colors.HexColor("#E5EBEF"))
        pdf.roundRect(
            bar_x, y, bar_w, bar_h, 3, fill=1, stroke=0
        )

        pdf.setFillColor(teal if i == predicted_idx else grey)
        pdf.roundRect(
            bar_x, y, max(1, bar_w * score / 100),
            bar_h, 3, fill=1, stroke=0,
        )

        pdf.setFillColor(dark)
        pdf.drawRightString(
            bar_x + bar_w + 48, y + 3, f"{score:.1f}%"
        )
        y -= 24

    y -= 8
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(margin, y, "Sampled frame predictions")
    y -= 21

    pdf.setFillColor(navy)
    pdf.rect(margin, y - 4, page_w - 2 * margin, 17, fill=1, stroke=0)

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 8)
    pdf.drawString(margin + 6, y + 2, "FRAME")
    pdf.drawString(margin + 55, y + 2, "TIME")
    pdf.drawString(margin + 135, y + 2, "PREDICTION")
    pdf.drawString(margin + 280, y + 2, "TOP-CLASS SCORE")

    y -= 15

    for i, probs in enumerate(frame_probs):
        if y < 48:
            break

        idx = int(np.argmax(probs))
        score = float(probs[idx]) * 100

        if i % 2 == 0:
            pdf.setFillColor(pale)
            pdf.rect(
                margin, y - 3, page_w - 2 * margin, 16,
                fill=1, stroke=0,
            )

        pdf.setFillColor(dark)
        pdf.setFont("Helvetica", 8)
        pdf.drawString(margin + 6, y + 2, str(i + 1))
        pdf.drawString(margin + 55, y + 2, f"{timestamps[i]:.1f}s")
        pdf.drawString(margin + 135, y + 2, labels[idx])
        pdf.drawString(margin + 280, y + 2, f"{score:.1f}%")

        y -= 16

    pdf.setFillColor(colors.HexColor("#7A3E00"))
    pdf.setFont("Helvetica", 8)
    pdf.drawString(
        margin, 23,
        "Prototype only. Scores are not calibrated risk or official alerts. "
        "Follow emergency authorities and human review.",
    )

    pdf.save()
    buffer.seek(0)

    return buffer.getvalue()


# =========================================================
# STREAMLIT INTERFACE
# =========================================================
st.title("🌍 AI Disaster Detection")

st.write(
    "Analyze a video using one of your trained five-class "
    "disaster classification models."
)

st.info(
    "This is an experimental classification tool, not an official "
    "emergency warning system. Verify important findings with official "
    "alerts and human review."
)

st.subheader("1. Choose a trained model")

model_name = st.selectbox(
    "Model",
    list(MODEL_OPTIONS.keys()),
    index=0,
)

model_path = MODEL_OPTIONS[model_name]

# Do not silently switch to another checkpoint if the selected file is absent.
if not os.path.isfile(model_path):
    st.warning(
        f"The selected model file `{model_path}` is not yet in your "
        "GitHub repository. Upload it to the same directory as `app.py` "
        "before using this option."
    )

st.caption(
    "Only the selected model is loaded for inference. Models that are "
    "missing from the repository cannot be used."
)

uploaded_video = st.file_uploader(
    "2. Upload a video",
    type=["mp4", "mov", "avi", "m4v"],
)

if uploaded_video is not None:
    st.success(
        f"Video ready: {uploaded_video.name} "
        f"({uploaded_video.size / (1024 * 1024):.2f} MB)"
    )

    if st.button("🔎 Analyze Video", type="primary"):
        try:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(
                    f"Selected model file is missing: {model_path}"
                )

            with st.spinner("Loading model and analyzing video..."):
                model, labels = get_model(model_path)

                video_bytes = uploaded_video.getvalue()
                suffix = (
                    os.path.splitext(uploaded_video.name)[1].lower()
                    or ".mp4"
                )

                frames, timestamps = extract_frames(
                    video_bytes, suffix=suffix
                )

                batch = prepare_frames(frames)

                raw_output = model.predict(batch, verbose=0)
                frame_probs = output_to_probabilities(raw_output)

                if frame_probs.shape[1] != len(labels):
                    raise ValueError(
                        "The model output count does not match the labels."
                    )

                mean_probs, vote_share, video_probs = (
                    aggregate_video_probabilities(frame_probs)
                )

            final_idx = int(np.argmax(video_probs))
            final_label = labels[final_idx]
            final_score = float(video_probs[final_idx]) * 100

            frame_pred_idx = np.argmax(frame_probs, axis=1)
            frame_top_scores = np.max(frame_probs, axis=1)

            matching_count = int(
                np.sum(frame_pred_idx == final_idx)
            )
            matching_rate = matching_count / len(frames) * 100

            st.success("Video analysis completed.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted class", final_label.upper())
            c2.metric("Combined model score", f"{final_score:.1f}%")
            c3.metric(
                "Frames matching prediction",
                f"{matching_count}/{len(frames)} ({matching_rate:.0f}%)",
            )

            st.caption(
                "The combined score blends average frame scores (70%) "
                "and frame-level voting (30%). It is a heuristic, not a "
                "calibrated probability of a real-world disaster."
            )

            st.subheader("Video-level class scores")

            score_df = pd.DataFrame({
                "Class": labels,
                "Video-level score (%)": (video_probs * 100).round(2),
                "Mean frame score (%)": (mean_probs * 100).round(2),
                "Frame vote share (%)": (vote_share * 100).round(2),
            }).sort_values(
                "Video-level score (%)", ascending=False
            )

            st.dataframe(
                score_df, use_container_width=True, hide_index=True
            )

            st.bar_chart(
                score_df.set_index("Class")["Video-level score (%)"]
            )

            st.subheader("Frame-by-frame predictions")

            frame_rows = []

            for i, probs in enumerate(frame_probs):
                idx = int(np.argmax(probs))

                frame_rows.append({
                    "Frame": i + 1,
                    "Time (seconds)": round(float(timestamps[i]), 2),
                    "Predicted class": labels[idx],
                    "Top-class score (%)": round(
                        float(probs[idx]) * 100, 2
                    ),
                })

            st.dataframe(
                pd.DataFrame(frame_rows),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Sampled video frames")

            columns = st.columns(3)

            for i, frame in enumerate(frames):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                idx = int(frame_pred_idx[i])

                with columns[i % 3]:
                    st.image(
                        rgb,
                        caption=(
                            f"Frame {i + 1} • {timestamps[i]:.1f}s • "
                            f"{labels[idx]} • "
                            f"{frame_top_scores[i] * 100:.1f}%"
                        ),
                        use_container_width=True,
                    )

            pdf_bytes = make_pdf(
                uploaded_video.name,
                model_name,
                labels,
                timestamps,
                frame_probs,
                video_probs,
            )

            st.download_button(
                "📄 Download PDF report",
                data=pdf_bytes,
                file_name="disaster_detection_report.pdf",
                mime="application/pdf",
            )

        except Exception as exc:
            st.error(f"Video analysis failed: {exc}")
            st.caption(
                "Check the selected model file, model compatibility, "
                "and Streamlit app logs if the error persists."
            )

st.divider()
st.caption(
    "AI Disaster Detection • Educational classification prototype"
)
