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
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth

# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="AI Disaster Detection",
    page_icon="🌍",
    layout="wide"
)

MODEL_PATH = "disaster_classifier_5class.keras"
LABELS_PATH = "disaster_classifier_5class_labels.json"
IMAGE_SIZE = 224
MAX_FRAMES = 24
DEFAULT_LABELS = ["earthquake", "fire", "flood", "landslide", "normal"]

# --------------------------------------------------
# LABELS AND MODEL
# --------------------------------------------------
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
            labels = [data[k] for k in sorted(data, key=lambda x: int(x))]
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in data.values()):
            labels = [k for k, v in sorted(data.items(), key=lambda item: item[1])]
        else:
            raise ValueError("Unsupported labels JSON format.")
    else:
        raise ValueError("Unsupported labels JSON format.")
    return [str(x) for x in labels]


@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    model = load_model(MODEL_PATH, compile=False)
    labels = load_labels(LABELS_PATH)
    output_count = int(model.output_shape[-1])
    if len(labels) != output_count:
        raise ValueError(
            f"Model has {output_count} outputs but labels file has {len(labels)} labels."
        )
    return model, labels

# --------------------------------------------------
# VIDEO FRAME PROCESSING
# --------------------------------------------------
def extract_frames(video_bytes, suffix=".mp4"):
    frames, timestamps = [], []
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(video_bytes)
            temp_path = f.name
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise ValueError("Unable to open this video. Try an MP4, MOV, or AVI file.")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if total_frames <= 0:
            cap.release()
            raise ValueError("No readable frames were found in this video.")
        indices = np.unique(np.linspace(0, total_frames - 1, min(MAX_FRAMES, total_frames), dtype=int))
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
                timestamps.append(float(index) / fps if fps > 0 else float(index))
        cap.release()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
    if not frames:
        raise ValueError("Could not extract any usable frames.")
    return frames, timestamps


def prepare_frames(frames):
    prepared = []
    for frame in frames:
        resized = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        # Keep raw 0-255 pixel values; model includes preprocessing layers.
        prepared.append(rgb.astype(np.float32))
    return np.stack(prepared, axis=0)


def output_to_probabilities(output):
    output = np.asarray(output, dtype=np.float64)
    if output.ndim == 1:
        output = output.reshape(1, -1)
    if not np.all(np.isfinite(output)):
        raise ValueError("The model returned invalid numeric predictions.")
    already_probabilities = (
        np.all(output >= 0) and np.all(output <= 1)
        and np.allclose(output.sum(axis=1), 1.0, atol=1e-3)
    )
    if already_probabilities:
        return output
    shifted = output - np.max(output, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def aggregate_video_probabilities(frame_probs):
    """Blend average frame scores with frame-level voting for video prediction.

    This is a simple heuristic, not a calibrated probability. More frames help
    cover short events, while voting reduces dependence on a few high-score frames.
    """
    frame_probs = np.asarray(frame_probs, dtype=np.float64)
    if frame_probs.ndim != 2 or frame_probs.shape[0] == 0:
        raise ValueError("No valid frame predictions were produced.")
    mean_probs = np.mean(frame_probs, axis=0)
    frame_votes = np.argmax(frame_probs, axis=1)
    vote_share = np.bincount(frame_votes, minlength=frame_probs.shape[1]).astype(np.float64)
    vote_share /= len(frame_votes)
    combined = 0.7 * mean_probs + 0.3 * vote_share
    total = combined.sum()
    if total > 0:
        combined /= total
    return mean_probs, vote_share, combined

# --------------------------------------------------
# ONE-PAGE LANDSCAPE PDF REPORT
# --------------------------------------------------
def make_pdf(video_name, labels, frames, timestamps, frame_probs, mean_probs):
    """Create a compact, single-page landscape A4 report with frame-level scores."""
    buf = io.BytesIO()
    page_w, page_h = landscape(A4)
    c = canvas.Canvas(buf, pagesize=(page_w, page_h))

    navy = colors.HexColor("#123B52")
    teal = colors.HexColor("#0E7490")
    pale = colors.HexColor("#EAF3F6")
    light = colors.HexColor("#F5F8FA")
    dark = colors.HexColor("#18212B")
    grey = colors.HexColor("#5D6B75")
    red = colors.HexColor("#B42318")
    green = colors.HexColor("#18794E")

    margin = 24
    c.setFillColor(colors.white)
    c.rect(0, 0, page_w, page_h, fill=1, stroke=0)

    # Header
    c.setFillColor(navy)
    c.rect(0, page_h - 54, page_w, 54, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(margin, page_h - 32, "AI DISASTER DETECTION")
    c.setFont("Helvetica", 9)
    c.drawRightString(page_w - margin, page_h - 29, "VIDEO ANALYSIS REPORT")
    c.drawRightString(page_w - margin, page_h - 42, "Experimental model output • Not an official emergency alert")

    # Summary strip
    predicted_idx = int(np.argmax(mean_probs))
    predicted_label = labels[predicted_idx].upper()
    predicted_score = float(mean_probs[predicted_idx]) * 100
    earthquake_idx = next((i for i, x in enumerate(labels) if x.lower() == "earthquake"), None)
    disaster_idxs = [i for i, x in enumerate(labels) if x.lower() != "normal"]
    non_normal_mean = float(np.sum(mean_probs[disaster_idxs])) * 100 if disaster_idxs else 0
    top_frame_scores = np.max(frame_probs, axis=1) * 100
    top_frame_classes = np.argmax(frame_probs, axis=1)
    predicted_frame_count = int(np.sum(top_frame_classes == predicted_idx))
    total_frames = len(frames)
    predicted_frame_rate = (predicted_frame_count / total_frames * 100) if total_frames else 0

    summary_y = page_h - 82
    card_h = 42
    gap = 8
    card_w = (page_w - 2 * margin - 3 * gap) / 4
    summary = [
        ("VIDEO", video_name[:28]),
        ("OVERALL CLASS", predicted_label),
        ("MEAN CLASS SCORE", f"{predicted_score:.1f}%"),
        ("FRAMES MATCHING TOP CLASS", f"{predicted_frame_count}/{total_frames} ({predicted_frame_rate:.0f}%)"),
    ]
    for i, (label, value) in enumerate(summary):
        x = margin + i * (card_w + gap)
        c.setFillColor(pale if i != 1 else colors.HexColor("#DDF4E7"))
        c.roundRect(x, summary_y - card_h, card_w, card_h, 7, fill=1, stroke=0)
        c.setFillColor(grey)
        c.setFont("Helvetica-Bold", 7)
        c.drawString(x + 9, summary_y - 13, label)
        c.setFillColor(green if i == 1 and predicted_label != "NORMAL" else navy)
        c.setFont("Helvetica-Bold", 11 if i != 0 else 9)
        c.drawString(x + 9, summary_y - 29, value[:38])

    # Main layout: left class score bars and right frame table + thumbnails.
    content_top = summary_y - card_h - 14
    footer_h = 25
    content_bottom = footer_h + 12
    content_h = content_top - content_bottom
    left_x = margin
    left_w = 220
    right_x = left_x + left_w + 16
    right_w = page_w - margin - right_x

    # Class scores left panel
    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(left_x, content_top - 10, "CLASS SCORES")
    c.setFont("Helvetica", 7.5)
    c.setFillColor(grey)
    c.drawString(left_x, content_top - 22, "Combined video-level score")

    bar_top = content_top - 43
    bar_height = 14
    bar_gap = 12
    max_bar_w = left_w - 62
    for i, label in enumerate(labels):
        y = bar_top - i * (bar_height + bar_gap)
        score = float(mean_probs[i]) * 100
        c.setFillColor(dark)
        c.setFont("Helvetica", 8)
        c.drawString(left_x, y + 3, label[:12].capitalize())
        c.setFillColor(colors.HexColor("#E5EBEF"))
        c.roundRect(left_x + 66, y, max_bar_w, bar_height, 3, fill=1, stroke=0)
        c.setFillColor(teal if i == predicted_idx else colors.HexColor("#8CA9B8"))
        c.roundRect(left_x + 66, y, max(2, max_bar_w * score / 100), bar_height, 3, fill=1, stroke=0)
        c.setFillColor(dark)
        c.setFont("Helvetica-Bold", 8)
        c.drawRightString(left_x + left_w, y + 3, f"{score:.1f}%")

    # Interpretation box
    note_y = bar_top - len(labels) * (bar_height + bar_gap) - 3
    note_h = max(80, content_bottom + 12 - note_y)
    c.setFillColor(light)
    c.roundRect(left_x, note_y - note_h + 10, left_w, note_h, 6, fill=1, stroke=0)
    c.setFillColor(navy)
    c.setFont("Helvetica-Bold", 8)
    c.drawString(left_x + 8, note_y - 8, "HOW TO READ THIS")
    c.setFillColor(dark)
    c.setFont("Helvetica", 7.2)
    notes = [
        f"Top class: {predicted_label}",
        f"Top-class frame share: {predicted_frame_rate:.1f}%",
        f"Combined non-normal score: {non_normal_mean:.1f}%",
        "Scores are model outputs, not calibrated risk.",
        "Verify with official alerts and human review.",
    ]
    for j, line in enumerate(notes):
        c.drawString(left_x + 8, note_y - 22 - j * 12, line[:42])

    # Frame table on right
    c.setFillColor(dark)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(right_x, content_top - 10, "FRAME-BY-FRAME PREDICTIONS")
    c.setFont("Helvetica", 7.5)
    c.setFillColor(grey)
    c.drawString(right_x, content_top - 22, "Score shown is the top-class score for each sampled frame")

    table_top = content_top - 34
    header_h = 17
    row_h = min(20, (content_h - 45) / (total_frames + 0.25))
    row_h = max(12, row_h)
    cols = [right_x, right_x + 34, right_x + 91, right_x + 174, right_x + 248, right_x + right_w]
    # column headings
    c.setFillColor(navy)
    c.roundRect(right_x, table_top - header_h, right_w, header_h, 3, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 7)
    c.drawString(cols[0] + 5, table_top - 11, "#")
    c.drawString(cols[1] + 4, table_top - 11, "TIME")
    c.drawString(cols[2] + 4, table_top - 11, "PREDICTION")
    c.drawString(cols[3] + 4, table_top - 11, "TOP SCORE")
    c.drawString(cols[4] + 4, table_top - 11, "SCORE BAR")

    for i in range(total_frames):
        y_top = table_top - header_h - i * row_h
        y = y_top - row_h
        pred_idx = int(top_frame_classes[i])
        pred_name = labels[pred_idx]
        score = float(top_frame_scores[i])
        if i % 2 == 0:
            c.setFillColor(light)
            c.rect(right_x, y, right_w, row_h, fill=1, stroke=0)
        if pred_idx == predicted_idx:
            c.setFillColor(colors.HexColor("#E2F3E9"))
            c.rect(right_x + 91, y, cols[3] - cols[2], row_h, fill=1, stroke=0)
        c.setFillColor(dark)
        c.setFont("Helvetica", 7)
        baseline = y + max(3, (row_h - 7) / 2)
        c.drawString(cols[0] + 5, baseline, str(i + 1))
        c.drawString(cols[1] + 4, baseline, f"{timestamps[i]:.1f}s")
        c.setFont("Helvetica-Bold" if pred_idx == predicted_idx else "Helvetica", 7)
        c.drawString(cols[2] + 4, baseline, pred_name[:13])
        c.setFont("Helvetica", 7)
        c.drawRightString(cols[4] - 5, baseline, f"{score:.1f}%")
        bx = cols[4] + 4
        bw = max(12, cols[5] - bx - 8)
        bh = min(6, row_h - 5)
        by = y + (row_h - bh) / 2
        c.setFillColor(colors.HexColor("#E0E7EB"))
        c.roundRect(bx, by, bw, bh, 2, fill=1, stroke=0)
        c.setFillColor(teal if pred_idx == predicted_idx else colors.HexColor("#93AAB6"))
        c.roundRect(bx, by, max(1, bw * score / 100), bh, 2, fill=1, stroke=0)
        c.setStrokeColor(colors.HexColor("#E2E8EC"))
        c.line(right_x, y, right_x + right_w, y)

    # Tiny frame strip at the bottom of the right panel (if space permits)
    thumbs_label_y = content_bottom + 18
    if thumbs_label_y < table_top - header_h - total_frames * row_h - 2:
        c.setFillColor(grey)
        c.setFont("Helvetica", 6.5)
        c.drawString(right_x, thumbs_label_y, "Frame thumbnails are shown in the live app; PDF prioritizes readable frame scores.")

    # Footer disclaimer
    c.setFillColor(colors.HexColor("#FFF4E5"))
    c.roundRect(margin, 8, page_w - 2 * margin, 20, 5, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#7A3E00"))
    c.setFont("Helvetica-Bold", 7)
    disclaimer = (
        "EARLY REVIEW AID ONLY — Not a confirmed disaster alert. "
        "Model scores can be wrong; do not use this report alone to make safety-critical decisions. "
        "Follow official emergency services and local authorities."
    )
    c.drawString(margin + 8, 15, disclaimer)

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.getvalue()

# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------
st.title("🌍 AI Disaster Detection")
st.write("Upload a video to analyze sampled frames with your five-class classifier.")
st.info(
    "Experimental classification prototype only. It is not an official emergency warning system. "
    "Use official alerts and human review for safety decisions."
)

try:
    model, labels = get_model()
except Exception as exc:
    st.error(f"Could not load model or labels: {exc}")
    st.stop()

uploaded_video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "m4v"])

if uploaded_video is not None:
    file_size_mb = uploaded_video.size / (1024 * 1024)
    st.success(
        f"Video ready: {uploaded_video.name} "
        f"({file_size_mb:.2f} MB)"
    )

    if st.button("🔎 Analyze Video", type="primary"):
        with st.spinner("Sampling video frames and running predictions..."):
            try:
                video_bytes = uploaded_video.getvalue()
                suffix = os.path.splitext(uploaded_video.name)[1].lower() or ".mp4"
                frames, timestamps = extract_frames(video_bytes, suffix=suffix)
                batch = prepare_frames(frames)
                raw_output = model.predict(batch, verbose=0)
                frame_probs = output_to_probabilities(raw_output)

                if frame_probs.shape[1] != len(labels):
                    raise ValueError("Model output count does not match class labels.")

                mean_probs, vote_share, video_probs = aggregate_video_probabilities(frame_probs)
                final_idx = int(np.argmax(video_probs))
                final_label = labels[final_idx]
                final_score = float(video_probs[final_idx]) * 100
                frame_pred_idx = np.argmax(frame_probs, axis=1)
                frame_top_scores = np.max(frame_probs, axis=1)
                matching_count = int(np.sum(frame_pred_idx == final_idx))
                matching_rate = matching_count / len(frames) * 100

                st.success("Analysis completed.")
                c1, c2, c3 = st.columns(3)
                c1.metric("Video-level prediction", final_label.upper())
                c2.metric("Mean score for selected class", f"{final_score:.1f}%")
                c3.metric("Frames matching top class", f"{matching_count}/{len(frames)} ({matching_rate:.0f}%)")
                st.caption(
                    "The video-level score blends average frame scores (70%) and the share of frame-level votes (30%). "
                    "This is a heuristic, not a calibrated probability or a guarantee of correctness. "
                    "Frame match rate is not the probability that a disaster is occurring."
                )

                score_df = pd.DataFrame({
                    "Class": labels,
                    "Video-level score (%)": (video_probs * 100).round(2),
                    "Mean frame score (%)": (mean_probs * 100).round(2),
                    "Frame vote share (%)": (vote_share * 100).round(2),
                }).sort_values("Video-level score (%)", ascending=False)
                st.subheader("Video-level class scores")
                st.dataframe(score_df, use_container_width=True, hide_index=True)
                st.bar_chart(score_df.set_index("Class")["Video-level score (%)"])

                frame_rows = []
                for i, probs in enumerate(frame_probs):
                    idx = int(np.argmax(probs))
                    frame_rows.append({
                        "Frame": i + 1,
                        "Time (seconds)": round(float(timestamps[i]), 2),
                        "Predicted class": labels[idx],
                        "Top-class score (%)": round(float(probs[idx]) * 100, 2),
                        "Overall class score (%)": round(float(probs[final_idx]) * 100, 2),
                    })
                st.subheader("Frame-by-frame predictions")
                st.dataframe(pd.DataFrame(frame_rows), use_container_width=True, hide_index=True)

                st.subheader("Sampled frames")
                cols = st.columns(3)
                for i, frame in enumerate(frames):
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    idx = int(frame_pred_idx[i])
                    with cols[i % 3]:
                        st.image(
                            rgb,
                            caption=(
                                f"Frame {i + 1} • {timestamps[i]:.1f}s • "
                                f"{labels[idx]} • top score {frame_top_scores[i] * 100:.1f}%"
                            ),
                            use_container_width=True
                        )

                pdf_bytes = make_pdf(
                    uploaded_video.name, labels, frames, timestamps,
                    frame_probs, video_probs
                )
                st.download_button(
                    "📄 Download one-page PDF report",
                    data=pdf_bytes,
                    file_name="disaster_detection_one_page_report.pdf",
                    mime="application/pdf"
                )

            except Exception as exc:
                st.error(f"Video analysis failed: {exc}")
                st.caption("If the app runs out of memory, check the Streamlit app logs.")

st.divider()
st.caption("AI Disaster Detection • Educational classification prototype")
