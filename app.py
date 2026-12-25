import base64
import io
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import tensorflow as tf
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
LABELS_PATH = ROOT / "models" / "class_names.json"
EVALUATION_PATH = ROOT / "models" / "evaluation.json"
IMAGE_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

st.set_page_config(
    page_title="Verdant | Plant Health",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #18372c; --muted: #5b7567; --green: #187653;
        --pale: #f2f7ef; --line: #dce9dc; --white: #ffffff;
    }
    html, body, [class*="css"] { font-family: "Segoe UI", Arial, sans-serif; color: var(--ink); }
    .stApp, [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 92% 3%, rgba(196, 224, 123, .16), transparent 30rem),
            var(--pale);
    }
    main .block-container { max-width: 1440px; padding: 2rem 2.6rem 3rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #123f34 0%, #174e3c 58%, #1b5b42 100%);
        border-right: 1px solid #285d48;
    }
    [data-testid="stSidebar"] > div:first-child { padding: 1.5rem 1rem 1.5rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 8px; color: #e4f0e5; padding: 3px 7px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: rgba(215, 239, 124, .15); color: #e6f58b;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input { accent-color: #d7ef7c; }
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] > div > div > div:first-child {
        background: #d7ef7c !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] > div > div > div:first-child > div {
        background: #174e3c !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #d6e6db; }
    [data-testid="stSidebar"] hr { border-color: rgba(225, 243, 226, .2); }
    .brand { display:flex; align-items:center; gap:11px; padding: 0 0 1.45rem; }
    .brand-mark { width:38px; height:38px; display:grid; place-items:center; border-radius:11px; background:#d7ef7c; color:#174b37; font-size:18px; font-weight:800; box-shadow:0 5px 16px rgba(0,0,0,.15); }
    .brand-name { font-size:15px; line-height:1.2; font-weight:750; letter-spacing:1.4px; color:#fff; }
    .brand-caption { color:#b9d6c3; font-size:9px; letter-spacing:1.15px; margin-top:4px; }
    .sidebar-label, .page-overline, .panel-kicker { color:#688875; text-transform:uppercase; letter-spacing:1.25px; font-size:10px; font-weight:700; }
    [data-testid="stSidebar"] .sidebar-label { color:#a9cdb5; }
    .sidebar-label { padding: 1rem 0 .45rem; }
    .sidebar-status { display:flex; gap:8px; align-items:center; color:#eef6eb; font-size:12px; padding-top:1rem; }
    .status-dot { width:8px; height:8px; border-radius:50%; background:#d7ef7c; display:inline-block; box-shadow:0 0 0 3px rgba(215,239,124,.18); }
    h1, h2, h3 { color:var(--ink) !important; letter-spacing:-.45px !important; }
    h1 { font-size:30px !important; line-height:1.2 !important; margin:.35rem 0 .45rem !important; }
    h2 { font-size:20px !important; }
    .page-description { color:var(--muted); font-size:14px; line-height:1.6; margin-bottom:1.25rem; }
    .dashboard-hero {
        position:relative; overflow:hidden; min-height:225px; padding:30px 36px;
        margin:0 0 25px; border-radius:20px;
        background:linear-gradient(112deg, #12483a 0%, #16714f 58%, #39945d 100%);
        box-shadow:0 18px 38px rgba(25,92,61,.17);
    }
    .dashboard-hero::before {
        content:""; position:absolute; width:360px; height:360px; border-radius:50%;
        right:-100px; top:-195px; background:rgba(222,244,142,.12);
    }
    .hero-copy { position:relative; z-index:1; max-width:650px; }
    .hero-eyebrow { color:#def18b; font-size:10px; font-weight:750; letter-spacing:1.7px; text-transform:uppercase; }
    .hero-title { color:#fff; font-size:clamp(34px,4vw,48px); line-height:1.07; letter-spacing:-1.6px; font-weight:750; margin:13px 0 10px; }
    .hero-subtitle { max-width:540px; color:#e0f0e5; font-size:14px; line-height:1.6; }
    .hero-meta { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-top:19px; color:#edf5e6; font-size:11px; }
    .hero-pill { display:inline-flex; align-items:center; gap:7px; border:1px solid rgba(233,247,205,.36); background:rgba(255,255,255,.1); border-radius:999px; padding:7px 11px; font-size:10px; font-weight:700; letter-spacing:.45px; }
    .hero-graphic { position:absolute; z-index:0; width:270px; height:220px; right:35px; top:50%; transform:translateY(-50%); opacity:.96; }
    [data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-color:var(--line) !important; border-radius:13px !important; box-shadow:0 6px 20px rgba(32,79,51,.045); }
    [data-testid="stHorizontalBlock"] > div:nth-child(1) [data-testid="stVerticalBlockBorderWrapper"] { border-top:3px solid #37a77b !important; }
    [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stVerticalBlockBorderWrapper"] { border-top:3px solid #dfaa44 !important; }
    [data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stVerticalBlockBorderWrapper"] { border-top:3px solid #ef8660 !important; }
    [data-testid="stMetricLabel"] { color:#60796b; font-size:11px; font-weight:650; }
    [data-testid="stMetricValue"] { color:#167653; font-size:27px; font-weight:750; }
    .metric-note, .fine-print { color:#71877a; font-size:11px; line-height:1.55; }
    .panel-kicker { margin-bottom:8px; }
    .panel-heading { color:#233f31; font-size:16px; font-weight:700; margin:0 0 5px; }
    .panel-copy { color:#668071; font-size:12px; line-height:1.6; margin-bottom:1rem; }
    .guideline { display:flex; gap:12px; padding:12px 0; border-top:1px solid #edf3ec; }
    .guideline-index { color:#26966c; font-size:10px; font-weight:800; letter-spacing:.6px; min-width:22px; padding-top:2px; }
    .guideline-title { color:#263f31; font-size:12px; font-weight:700; margin-bottom:3px; }
    .guideline-copy { color:#71877a; font-size:11px; line-height:1.5; }
    .result-label { color:#68766e; font-size:10px; letter-spacing:1.15px; text-transform:uppercase; font-weight:700; }
    .result-name { font-size:24px; line-height:1.25; font-weight:750; color:#167653; margin:7px 0 14px; }
    .stButton > button { border-radius:8px; min-height:40px; font-weight:650; }
    [data-testid="stFileUploader"] { border:1px dashed #8db9a0; border-radius:10px; background:#f7fbf6; }
    [data-testid="stFileUploaderDropzone"] { background:#f7fbf6; }
    div[data-testid="stExpander"] { border:1px solid var(--line); border-radius:9px; }
    .stProgress > div > div > div { background-color:#25a875; }
    @media (max-width: 900px) {
      main .block-container { padding:1.25rem 1rem 2rem; }
      h1 { font-size:26px !important; }
      .hero-graphic { width:190px; right:-20px; opacity:.48; }
      .dashboard-hero { padding:26px 24px; }
      .hero-title { font-size:36px; }
    }
    @media (max-width: 600px) {
      .hero-graphic { display:none; }
      .dashboard-hero { min-height:0; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_labels():
    if not LABELS_PATH.is_file():
        return None
    with LABELS_PATH.open("r", encoding="utf-8") as file:
        labels = json.load(file)
    if not isinstance(labels, list) or not labels or not all(
        isinstance(label, str) for label in labels
    ):
        raise ValueError(f"Invalid class label file: {LABELS_PATH}")
    return labels


def load_evaluation():
    if not EVALUATION_PATH.is_file():
        return None
    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        results = json.load(file)
    if not isinstance(results, dict):
        raise ValueError(f"Invalid evaluation file: {EVALUATION_PATH}")
    accuracy = results.get("accuracy")
    if not isinstance(accuracy, (int, float)) or not 0 <= accuracy <= 1:
        raise ValueError(f"Invalid validation accuracy in {EVALUATION_PATH}")
    if not isinstance(results.get("per_class"), dict):
        raise ValueError(f"Invalid per-class results in {EVALUATION_PATH}")
    for class_name, class_result in results["per_class"].items():
        support = class_result.get("support") if isinstance(class_result, dict) else None
        if not isinstance(support, int) or support < 0:
            raise ValueError(
                f"Invalid validation support for {class_name!r} in {EVALUATION_PATH}"
            )
    return results


def load_model():
    labels = load_labels()
    if not MODEL_PATH.is_file() or labels is None:
        return None, None
    return tf.keras.models.load_model(MODEL_PATH), labels


@st.cache_resource
def cached_model():
    return load_model()


def pretty_label(label):
    if label.startswith("Pepper__bell___"):
        crop = "Bell pepper"
        disease = label.removeprefix("Pepper__bell___")
    elif label.startswith("Potato___"):
        crop = "Potato"
        disease = label.removeprefix("Potato___")
    elif label.startswith("Tomato___"):
        crop = "Tomato"
        disease = label.removeprefix("Tomato___")
    elif label.startswith("Tomato_"):
        crop = "Tomato"
        disease = label.removeprefix("Tomato_")
    else:
        return " ".join(label.replace("_", " ").split()).title()

    disease = disease.replace("__", "_").strip("_")
    if disease.lower().startswith(f"{crop.lower()}_"):
        disease = disease[len(crop) + 1 :]
    disease = disease.replace("YellowLeaf", "Yellow Leaf").replace("_", " ")
    return f"{crop} · {' '.join(disease.split()).title()}"


def recommendations_for(label):
    normalized = label.lower()
    if "healthy" in normalized:
        return (
            "No disease pattern was identified. Continue routine monitoring and keep "
            "watering consistent at the soil level.",
            "Maintain airflow around plants, remove old plant debris, and inspect leaves "
            "regularly for changes.",
        )
    if "mosaic_virus" in normalized or "yellowleaf__curl_virus" in normalized:
        return (
            "There is no curative treatment for plant viruses. Isolate suspect plants and "
            "ask a local extension service how to manage or remove them.",
            "Clean tools and hands between plants; monitor for insect vectors and use "
            "locally recommended integrated pest-management measures.",
        )
    if "late_blight" in normalized:
        return (
            "Late blight can spread quickly. Avoid handling wet plants, remove affected "
            "material as locally advised, and contact a local extension service promptly.",
            "Keep foliage dry, improve airflow, and ask local experts about appropriate "
            "prevention options for your crop and region.",
        )
    if "spider_mites" in normalized:
        return (
            "Check the undersides of leaves and isolate heavily affected container plants "
            "if practical. A gentle water rinse may help dislodge mites.",
            "Reduce plant stress, monitor leaf undersides, and seek local integrated "
            "pest-management guidance before using a control product.",
        )
    if "bacterial_spot" in normalized:
        return (
            "Remove severely affected leaves when practical and clean tools between plants. "
            "Avoid working with wet foliage.",
            "Water at the soil, improve airflow, and ask a local specialist about "
            "region-appropriate prevention.",
        )
    if any(
        disease in normalized
        for disease in ("early_blight", "target_spot", "leaf_mold", "septoria_leaf_spot")
    ):
        return (
            "Remove heavily affected lower leaves when practical and dispose of plant "
            "debris according to local guidance.",
            "Water at the soil, space plants for airflow, and rotate crops where practical.",
        )
    return (
        "Inspect several leaves and compare symptoms with local crop-health guidance "
        "before taking action.",
        "Keep foliage dry where practical, maintain airflow, and consult a local "
        "agricultural specialist for treatment decisions.",
    )


def render_inline_image(image, alt_text):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    preview = image.convert("RGB")
    preview.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        preview.save(buffer, format="JPEG", quality=82, optimize=True)
        encoded_image = base64.b64encode(buffer.getvalue()).decode("ascii")
    st.markdown(
        f'<img src="data:image/jpeg;base64,{encoded_image}" alt="{alt_text}" '
        'style="display:block;width:100%;height:auto;object-fit:contain;border-radius:10px;">',
        unsafe_allow_html=True,
    )


def make_gradcam(model, image_batch, class_index):
    with tf.GradientTape() as tape:
        outputs = model(image_batch, training=False)
        if not isinstance(outputs, dict) or not {
            "feature_maps",
            "predictions",
        }.issubset(outputs):
            raise ValueError("The model does not expose Grad-CAM feature maps.")
        feature_maps = outputs["feature_maps"]
        predictions = outputs["predictions"]
        score = predictions[:, class_index]
    gradients = tape.gradient(score, feature_maps)
    if gradients is None:
        raise ValueError("The model did not return gradients for the heatmap.")
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    heatmap = tf.reduce_sum(feature_maps[0] * weights[0], axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    heatmap = tf.where(maximum > 0, heatmap / maximum, heatmap)
    return heatmap.numpy()


def render_diagnosis(upload):
    if upload.size > MAX_UPLOAD_BYTES:
        st.error("This image is larger than 10 MB. Choose a smaller image and try again.")
        return
    try:
        with Image.open(upload) as source:
            if source.width * source.height > 25_000_000:
                st.error("This image has too many pixels to process. Choose a smaller photo.")
                return
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError):
        LOGGER.warning("Unable to decode the uploaded leaf image.", exc_info=True)
        st.error(
            "We couldn't read this as an image. Try a valid JPG or PNG photo and upload again."
        )
        return

    try:
        model, labels = cached_model()
    except (OSError, ValueError):
        LOGGER.exception("Unable to load the saved plant-disease model.")
        st.error(
            "The model files are present but could not be loaded. Retrain the model "
            "and check the saved model and class-label files."
        )
        return
    if model is None:
        render_inline_image(image, "Uploaded leaf image")
        st.caption("Uploaded leaf image")
        st.warning(
            "The image is ready, but a trained model has not been added yet. "
            "Run `python train_model.py` to train the model from the included dataset."
        )
        return

    resized = tf.image.resize(np.asarray(image, dtype=np.uint8), IMAGE_SIZE)
    image_batch = tf.expand_dims(tf.cast(resized, tf.float32), axis=0)
    predictions = model.predict(image_batch, verbose=0)
    if isinstance(predictions, dict):
        predictions = predictions["predictions"]
    probabilities = predictions[0]
    if len(probabilities) != len(labels):
        st.error(
            "The model output does not match the saved class labels. "
            "Please retrain the model and try again."
        )
        return
    best_index = int(np.argmax(probabilities))
    confidence = float(probabilities[best_index])
    top_indices = np.argsort(probabilities)[::-1][: min(3, len(labels))]

    left, right = st.columns([1, 1.12], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">UPLOADED IMAGE</div>', unsafe_allow_html=True)
            render_inline_image(image, "Uploaded leaf image")
            st.caption("A single, well-lit leaf is easiest to assess.")
    with right:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">MODEL ASSESSMENT</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="result-name">{pretty_label(labels[best_index])}</div>',
                unsafe_allow_html=True,
            )
            st.progress(confidence, text=f"Model confidence · {confidence:.1%}")
            st.markdown("#### Top 3 possible matches")
            top_predictions = pd.DataFrame(
                [
                    {
                        "Condition": pretty_label(labels[index]),
                        "Confidence": float(probabilities[index]),
                    }
                    for index in top_indices
                ]
            )
            st.bar_chart(
                top_predictions,
                x="Condition",
                y="Confidence",
                color="#37a77b",
                horizontal=True,
                height=180,
            )
            immediate_guidance, prevention_guidance = recommendations_for(
                labels[best_index]
            )
            st.markdown("#### Care guidance")
            st.markdown(f"- **Next step:** {immediate_guidance}")
            st.markdown(f"- **Prevention:** {prevention_guidance}")
            if confidence < 0.55:
                st.info(
                    "The model is uncertain. Try a sharper, well-lit photo, and consider "
                    "asking a local plant-health specialist to confirm."
                )
            elif "healthy" in labels[best_index].lower():
                st.success(
                    "No disease pattern was identified in this image. Keep monitoring "
                    "your plants as they grow."
                )
            else:
                st.info(
                    "Check a few leaves across the plant and compare with local guidance. "
                    "Avoid treating based on an AI result alone."
                )

            if st.toggle("Show model attention heatmap", value=False):
                try:
                    heatmap = make_gradcam(model, image_batch, best_index)
                    heatmap = cv2.resize(
                        heatmap, (image.width, image.height), interpolation=cv2.INTER_LINEAR
                    )
                    color_map = cv2.applyColorMap(
                        np.uint8(255 * heatmap), cv2.COLORMAP_TURBO
                    )
                    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
                    original = np.asarray(image)
                    overlay = cv2.addWeighted(original, 0.58, color_map, 0.42, 0)
                    render_inline_image(
                        overlay,
                        "Model attention areas; not a disease boundary.",
                    )
                    st.caption("Model attention areas; not a disease boundary.")
                except (ValueError, KeyError) as error:
                    st.warning(f"The model could not create a heatmap for this image: {error}")
    st.markdown(
        '<p class="fine-print">Verdant is an educational screening aid, not a '
        'diagnosis from an agricultural professional. Model results can be wrong, '
        'especially for photos and conditions unlike its training data.</p>',
        unsafe_allow_html=True,
    )


artifact_errors = []
try:
    available_labels = load_labels() or []
except (OSError, ValueError) as error:
    available_labels = []
    artifact_errors.append(f"Could not read class labels: {error}")
try:
    evaluation = load_evaluation()
except (OSError, ValueError) as error:
    evaluation = None
    artifact_errors.append(f"Could not read model evaluation: {error}")
validation_accuracy = evaluation["accuracy"] if evaluation else None
validation_sample_count = sum(
    item.get("support", 0)
    for item in evaluation["per_class"].values()
    if isinstance(item, dict)
) if evaluation else 0
model_ready = MODEL_PATH.is_file() and bool(available_labels)
crop_names = {
    display_name
    for label in available_labels
    for prefix, display_name in (
        ("Tomato", "Tomato"),
        ("Potato", "Potato"),
        ("Pepper", "Bell pepper"),
    )
    if label.lower().startswith(prefix.lower())
}

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">V</div><div>'
        '<div class="brand-name">VERDANT</div>'
        '<div class="brand-caption">CROP INTELLIGENCE</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Screening workspace", "Project overview"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="sidebar-label">MODEL STATUS</div>', unsafe_allow_html=True)
    status_text = "Model ready" if model_ready else "Model unavailable"
    status_color = "#3d805d" if model_ready else "#a16d36"
    st.markdown(
        f'<div class="sidebar-status"><span class="status-dot" '
        f'style="background:{status_color}"></span>{status_text}</div>',
        unsafe_allow_html=True,
    )
    st.caption("MobileNetV2 · TensorFlow")
    st.divider()
    st.caption("Screening support only. Confirm important decisions with a qualified local specialist.")

if page == "Screening workspace":
    status_badge = "MODEL READY" if model_ready else "MODEL UNAVAILABLE"
    st.markdown(
        f'<div class="dashboard-hero">'
        f'<div class="hero-copy">'
        f'<div class="hero-eyebrow">PLANT HEALTH / SCREENING</div>'
        f'<div class="hero-title" role="heading" aria-level="1">'
        f'A clearer view of<br>plant health.</div>'
        f'<div class="hero-subtitle">Screen a leaf photo for common crop conditions, '
        f'then review the result and confidence before choosing your next step.</div>'
        f'<div class="hero-meta"><span class="hero-pill"><span class="status-dot" '
        f'style="background:{status_color}"></span>{status_badge}</span>'
        f'<span>{len(available_labels)} supported classes</span></div></div>'
        f'<svg class="hero-graphic" viewBox="0 0 300 220" fill="none" aria-hidden="true">'
        f'<circle cx="170" cy="111" r="95" fill="#d9f27a" fill-opacity=".12"/>'
        f'<circle cx="170" cy="111" r="73" stroke="#e4f59b" stroke-opacity=".38" stroke-width="1.5"/>'
        f'<circle cx="170" cy="111" r="53" stroke="#e4f59b" stroke-opacity=".26" stroke-width="1.5"/>'
        f'<path d="M75 177c23-50 58-87 119-121" stroke="#e2f28b" stroke-width="5" stroke-linecap="round"/>'
        f'<path d="M101 141c-33 1-51-18-53-49 31-4 51 10 53 49Z" fill="#d9f27a"/>'
        f'<path d="M132 108c-9-33 6-57 34-75 17 26 10 53-34 75Z" fill="#b9e968"/>'
        f'<path d="M137 142c14-30 39-41 70-32-7 30-29 44-70 32Z" fill="#f3bd68"/>'
        f'<path d="M103 174c-3-26-21-41-49-43-1 27 15 43 49 43Z" fill="#95d878"/>'
        f'</svg></div>',
        unsafe_allow_html=True,
    )

    if not model_ready:
        missing_artifacts = [
            path.name for path in (MODEL_PATH, LABELS_PATH) if not path.is_file()
        ]
        st.warning(
            "The trained model is unavailable"
            + (f" (missing {', '.join(missing_artifacts)})" if missing_artifacts else "")
            + ". Run `python train_model.py` before screening images."
        )
    for error in artifact_errors:
        st.error(error)

    metric_columns = st.columns(3, gap="medium")
    with metric_columns[0]:
        with st.container(border=True):
            st.metric(
                "Balanced holdout accuracy",
                f"{validation_accuracy:.1%}" if validation_accuracy is not None else "—",
            )
            st.markdown(
                f'<div class="metric-note">Held-out sample: {validation_sample_count:,} images; '
                "not field-tested.</div>",
                unsafe_allow_html=True,
            )
    with metric_columns[1]:
        with st.container(border=True):
            st.metric(
                "Supported classes",
                len(available_labels) if available_labels else "—",
            )
            st.markdown(
                '<div class="metric-note">Disease and healthy leaf categories.</div>',
                unsafe_allow_html=True,
            )
    with metric_columns[2]:
        with st.container(border=True):
            st.metric("Crop types", len(crop_names) if crop_names else "—")
            st.markdown(
                '<div class="metric-note">Tomato, potato, and bell pepper.</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### New screening")
    st.markdown(
        '<div class="page-description">Use a clear, close-up photo. Results are '
        'screening indicators, not a confirmed diagnosis.</div>',
        unsafe_allow_html=True,
    )
    input_column, guidance_column = st.columns([1.25, 0.75], gap="large")
    with input_column:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">01 / IMAGE INPUT</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-heading">Upload a leaf image</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-copy">JPG or PNG · maximum 10 MB · one leaf per image</div>',
                unsafe_allow_html=True,
            )
            upload = st.file_uploader(
                "Leaf image",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                accept_multiple_files=False,
            )
            st.caption(
                "Images are processed for this session and are not saved to an app history."
            )
    with guidance_column:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">PHOTO GUIDANCE</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-heading">For a more useful result</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="guideline"><div class="guideline-index">01</div><div>'
                '<div class="guideline-title">Frame one leaf</div>'
                '<div class="guideline-copy">Keep the leaf in focus and fill most of the frame.</div></div></div>'
                '<div class="guideline"><div class="guideline-index">02</div><div>'
                '<div class="guideline-title">Use even daylight</div>'
                '<div class="guideline-copy">Avoid flash glare, deep shadows, and strong color filters.</div></div></div>'
                '<div class="guideline"><div class="guideline-index">03</div><div>'
                '<div class="guideline-title">Show the affected area</div>'
                '<div class="guideline-copy">Include visible spots or discoloration without cropping them out.</div></div></div>',
                unsafe_allow_html=True,
            )

    if upload:
        render_diagnosis(upload)

    st.markdown(
        '<div class="fine-print">Verdant is an educational screening aid. '
        'Model performance on controlled dataset images may not represent field conditions.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown('<div class="page-overline">PROJECT / OVERVIEW</div>', unsafe_allow_html=True)
    st.title("Project overview")
    st.markdown(
        '<div class="page-description">A computer-vision screening prototype for '
        'common leaf-health classes in the included PlantVillage dataset.</div>',
        unsafe_allow_html=True,
    )
    for error in artifact_errors:
        st.error(error)
    overview_left, overview_right = st.columns(2, gap="large")
    with overview_left:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">SYSTEM</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-heading">Model and dataset</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                "- **Architecture:** MobileNetV2 transfer learning\n"
                f"- **Model input:** {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} RGB image\n"
                f"- **Supported classes:** {len(available_labels)}\n"
                f"- **Supported crops:** {', '.join(sorted(crop_names)) if crop_names else '—'}"
            )
    with overview_right:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-kicker">INTERPRETATION</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="panel-heading">Scope and limitations</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                "The model was validated on a balanced sample from the included dataset. "
                "That score is not independent field validation. Similar symptoms, lighting, "
                "camera quality, and unseen conditions can affect results."
            )
            st.markdown(
                "Use the output as a first-pass screening aid. Confirm diagnoses and "
                "treatment decisions with a qualified local agricultural specialist."
            )
    st.markdown("### Model test summary")
    summary_columns = st.columns(3, gap="medium")
    with summary_columns[0]:
        st.metric(
            "Held-out accuracy",
            f"{validation_accuracy:.1%}" if validation_accuracy is not None else "—",
        )
    with summary_columns[1]:
        st.metric("Validation images", validation_sample_count or "—")
    with summary_columns[2]:
        st.metric("Evaluated classes", len(available_labels) if available_labels else "—")
    st.caption(
        "This is an internal held-out dataset test, not independent field validation."
    )
    with st.expander("View all supported class labels"):
        st.markdown("\n".join(f"- {pretty_label(label)}" for label in available_labels))
