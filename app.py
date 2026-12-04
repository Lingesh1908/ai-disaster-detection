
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
import matplotlib.pyplot as plt

from PIL import Image as PILImage
from tensorflow.keras.models import load_model

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    Table, TableStyle, PageBreak
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Disaster Detection",
    page_icon="🌍",
    layout="wide"
)

MODEL_PATH = "disaster_classifier_5class.keras"
LABELS_PATH = "disaster_classifier_5class_labels.json"
IMAGE_SIZE = 224
MAX_FRAMES = 12

DEFAULT_LABELS = [
    "earthquake",
    "fire",
    "flood",
    "landslide",
    "normal",
]


# --------------------------------------------------
# LOAD CLASS LABELS
# --------------------------------------------------

def load_labels(path):
    if not os.path.exists(path):
        st.warning(
            "Labels JSON was not found. Using the default "
            "class order. Please verify it matches your model."
        )
        return DEFAULT_LABELS

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        labels = data

    elif isinstance(data, dict):
        # Support {"class_names": [...]}
        if isinstance(data.get("class_names"), list):
            labels = data["class_names"]

        elif isinstance(data.get("labels"), list):
            labels = data["labels"]

        # Support {"0": "earthquake", "1": "fire", ...}
        elif all(str(k).isdigit() for k in data):
            labels = [
                data[k]
                for k in sorted(data, key=lambda x: int(x))
            ]

        # Support {"earthquake": 0, "fire": 1, ...}
        elif all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in data.values()
        ):
            labels = [
                key for key, value in
                sorted(data.items(), key=lambda item: item[1])
            ]

        else:
            raise ValueError(
                "Unsupported labels JSON structure. "
                "Expected a list or class-index mapping."
            )
    else:
        raise ValueError("Unsupported labels JSON format.")

    return [str(label) for label in labels]


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = load_model(MODEL_PATH, compile=False)
    labels = load_labels(LABELS_PATH)

    output_count = int(model.output_shape[-1])

    if len(labels) != output_count:
        raise ValueError(
            f"The model has {output_count} output classes, "
            f"but the labels file has {len(labels)} labels. "
            "Check the model and labels file."
        )

    return model, labels


# --------------------------------------------------
# EXTRACT VIDEO FRAMES
# --------------------------------------------------

def extract_frames(video_bytes):
    frames = []
    timestamps = []

    # OpenCV requires a file path for broad video compatibility.
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".mp4", delete=False
        ) as temp_file:
            temp_file.write(video_bytes)
            temp_path = temp_file.name

        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            raise ValueError(
                "Unable to open this video. Try another MP4, "
                "MOV, or AVI file."
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))

        if total_frames <= 0:
            raise ValueError(
                "No readable video frames were found."
            )

        # Sample frames across the whole video.
        sample_count = min(MAX_FRAMES, total_frames)
        indices = np.linspace(
            0, total_frames - 1, sample_count, dtype=int
        )
        indices = np.unique(indices)

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()

            if not ok or frame is None:
                continue

            frames.append(frame)

            timestamp = (
                float(index) / fps if fps > 0 else float(index)
            )
            timestamps.append(timestamp)

        cap.release()

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if not frames:
        raise ValueError("Could not extract any usable frames.")

    return frames, timestamps


# --------------------------------------------------
# PREPARE FRAMES FOR THE MODEL
# --------------------------------------------------

def prepare_frames(frames):
    prepared = []

    for frame in frames:
        resized = cv2.resize(
            frame,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        # IMPORTANT:
        # Keep pixel values in the 0-255 range.
        # This model has its own preprocessing layers.
        prepared.append(rgb.astype(np.float32))

    return np.stack(prepared, axis=0)


# --------------------------------------------------
# CONVERT MODEL OUTPUT TO PROBABILITIES
# --------------------------------------------------

def output_to_probabilities(output):
    output = np.asarray(output, dtype=np.float64)

    if output.ndim == 1:
        output = output.reshape(1, -1)

    if not np.all(np.isfinite(output)):
        raise ValueError(
            "The model returned invalid numeric predictions."
        )

    # If each row is already a probability distribution,
    # do not apply softmax a second time.
    is_probability = (
        np.all(output >= 0)
        and np.all(output <= 1)
        and np.allclose(
            output.sum(axis=1), 1.0, atol=1e-3
        )
    )

    if is_probability:
        return output

    # Otherwise interpret the outputs as logits and apply softmax.
    shifted = output - np.max(output, axis=1, keepdims=True)
    exp_values = np.exp(shifted)

    return exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )


# --------------------------------------------------
# BUILD PDF REPORT
# --------------------------------------------------

def create_pdf(labels, frame_results, mean_probabilities,
               frames, timestamps, video_name):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#164E63")
    )

    story = []

    predicted_index = int(np.argmax(mean_probabilities))
    predicted_label = labels[predicted_index]
    confidence = float(mean_probabilities[predicted_index]) * 100

    story.append(Paragraph(
        "AI Disaster Detection Report", title_style
    ))
    story.append(Spacer(1, 10))

    story.append(Paragraph(
        f"<b>Video:</b> {video_name}", styles["Normal"]
    ))
    story.append(Paragraph(
        f"<b>Video-level prediction:</b> "
        f"{predicted_label.upper()}",
        styles["Normal"]
    ))
    story.append(Paragraph(
        f"<b>Mean model score for selected class:</b> "
        f"{confidence:.2f}%",
        styles["Normal"]
    ))
    story.append(Paragraph(
        f"<b>Frames analyzed:</b> {len(frame_results)}",
        styles["Normal"]
    ))
    story.append(Spacer(1, 12))

    # Probability chart
    fig, ax = plt.subplots(figsize=(8, 3.5))
    order = np.argsort(mean_probabilities)[::-1]

    ax.bar(
        [labels[i] for i in order],
        [mean_probabilities[i] * 100 for i in order]
    )
    ax.set_ylabel("Mean model score (%)")
    ax.set_title("Video-level class scores")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()

    chart_buffer = io.BytesIO()
    fig.savefig(
        chart_buffer, format="png", dpi=220,
        bbox_inches="tight"
    )
    plt.close(fig)
    chart_buffer.seek(0)

    story.append(Image(
        chart_buffer, width=17 * cm, height=7.5 * cm
    ))
    story.append(Spacer(1, 10))

    story.append(Paragraph(
        "Frame-by-frame predictions", styles["Heading2"]
    ))

    table_data = [
        ["Frame", "Time (s)", "Predicted class", "Score (%)"]
    ]

    for result in frame_results:
        table_data.append([
            str(result["frame"]),
            f'{result["time"]:.2f}',
            result["label"],
            f'{result["confidence"] * 100:.2f}'
        ])

    table = Table(
        table_data,
        repeatRows=1,
        colWidths=[2 * cm, 2.5 * cm, 6.5 * cm, 3 * cm]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#164E63")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F1F5F9")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    story.append(table)
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Note: These are model predictions, not verified "
        "disaster alerts. Scores reflect the model's outputs "
        "for the sampled frames and are not guaranteed "
        "probabilities of a real-world disaster.",
        styles["Italic"]
    ))

    # Keyframe thumbnails
    story.append(PageBreak())
    story.append(Paragraph(
        "Selected Video Frames", styles["Heading1"]
    ))
    story.append(Spacer(1, 10))

    for i, frame in enumerate(frames):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        pil_img.thumbnail((900, 550))

        img_buffer = io.BytesIO()
        pil_img.save(img_buffer, format="PNG")
        img_buffer.seek(0)

        story.append(Paragraph(
            f"Frame {i + 1} — {timestamps[i]:.2f} seconds",
            styles["Heading3"]
        ))
        story.append(Image(
            img_buffer, width=15 * cm, height=8 * cm
        ))
        story.append(Spacer(1, 8))

        if i < len(frames) - 1:
            story.append(PageBreak())

    doc.build(story)
    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# WEBSITE INTERFACE
# --------------------------------------------------

st.title("🌍 AI Disaster Detection")
st.write(
    "Upload a video to analyze sampled frames using your "
    "five-class disaster classification model."
)

st.info(
    "This is an experimental classification tool. "
    "It does not replace official disaster warnings or "
    "emergency services."
)

with st.expander("Supported classes and model notes"):
    st.write(
        "The app supports earthquake, fire, flood, "
        "landslide, and normal classes. It samples up to "
        f"{MAX_FRAMES} frames per video."
    )
    st.write(
        "The video-level prediction averages the model's "
        "scores across sampled frames. This is a summary "
        "of sampled images, not a verified event detector."
    )

try:
    model, labels = get_model()
except Exception as exc:
    st.error(f"Could not load the model or labels: {exc}")
    st.stop()

uploaded_video = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi", "m4v"]
)

if uploaded_video is not None:
    st.video(uploaded_video)

    if st.button("🔎 Analyze Video", type="primary"):
        with st.spinner(
            "Extracting frames and running predictions..."
        ):
            try:
                frames, timestamps = extract_frames(
                    uploaded_video.getvalue()
                )

                batch = prepare_frames(frames)

                raw_predictions = model.predict(
                    batch, verbose=0
                )
                frame_probabilities = output_to_probabilities(
                    raw_predictions
                )

                if frame_probabilities.shape[1] != len(labels):
                    raise ValueError(
                        "The model output count does not match "
                        "the number of class labels."
                    )

                # Mean score across sampled frames.
                # This is generally more stable than choosing
                # the class from only one frame.
                mean_probabilities = np.mean(
                    frame_probabilities, axis=0
                )

                final_index = int(np.argmax(mean_probabilities))
                final_label = labels[final_index]
                final_score = float(
                    mean_probabilities[final_index]
                )

                frame_results = []

                for i, probabilities in enumerate(
                    frame_probabilities
                ):
                    idx = int(np.argmax(probabilities))

                    frame_results.append({
                        "frame": i + 1,
                        "time": timestamps[i],
                        "label": labels[idx],
                        "confidence": float(probabilities[idx]),
                    })

                st.success("Video analysis completed.")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Video-level prediction",
                    final_label.upper()
                )
                col2.metric(
                    "Mean score for predicted class",
                    f"{final_score * 100:.2f}%"
                )
                col3.metric(
                    "Frames analyzed",
                    len(frames)
                )

                st.caption(
                    "The score is averaged across sampled frames. "
                    "It is not a calibrated probability that a "
                    "real disaster is occurring."
                )

                # Mean score chart
                score_df = pd.DataFrame({
                    "Class": labels,
                    "Mean score (%)": mean_probabilities * 100
                }).sort_values(
                    "Mean score (%)", ascending=False
                )

                st.subheader("Video-level class scores")
                st.bar_chart(
                    score_df.set_index("Class")["Mean score (%)"]
                )
                st.dataframe(
                    score_df.round(2),
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Frame-by-frame predictions")

                frame_df = pd.DataFrame(frame_results)
                frame_df["confidence"] = (
                    frame_df["confidence"] * 100
                ).round(2)

                frame_df = frame_df.rename(columns={
                    "frame": "Frame",
                    "time": "Time (seconds)",
                    "label": "Predicted class",
                    "confidence": "Top-class score (%)"
                })

                st.dataframe(
                    frame_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Sampled frames")

                columns = st.columns(3)

                for i, frame in enumerate(frames):
                    rgb = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )
                    idx = int(np.argmax(frame_probabilities[i]))

                    with columns[i % 3]:
                        st.image(
                            rgb,
                            caption=(
                                f"Frame {i + 1} | "
                                f"{timestamps[i]:.1f}s | "
                                f"{labels[idx]} "
                                f"({frame_probabilities[i][idx] * 100:.1f}%)"
                            ),
                            use_container_width=True
                        )

                with st.spinner("Creating PDF report..."):
                    pdf_bytes = create_pdf(
                        labels=labels,
                        frame_results=frame_results,
                        mean_probabilities=mean_probabilities,
                        frames=frames,
                        timestamps=timestamps,
                        video_name=uploaded_video.name
                    )

                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name="disaster_detection_report.pdf",
                    mime="application/pdf"
                )

            except Exception as exc:
                st.error(
                    f"Video analysis failed: {exc}"
                )
                st.caption(
                    "If this is a deployment resource error, "
                    "check the Streamlit app logs."
                )

st.divider()
st.caption(
    "AI Disaster Detection | Educational demonstration "
    "using a trained image classification model"
)
