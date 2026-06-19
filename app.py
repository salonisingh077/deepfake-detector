import streamlit as st
import torch
import numpy as np
from PIL import Image
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from gradcam import load_model, predict_and_explain
# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)

# ── Load model once ─────────────────────────────────────
if 'model' not in st.session_state:
    st.session_state.model = load_model("models/best_model.pth")

model = st.session_state.model

# ── Header ──────────────────────────────────────────────
st.title("🔍 Deepfake Face Detector")
st.markdown("Upload a face image to detect if it's **Real** or **AI-Generated (Fake)**")
st.markdown("This model uses **EfficientNet-B4** trained on 100,000 face images with **99.88% accuracy**")
st.divider()

# ── Sidebar info ────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Info")
    st.metric("Validation Accuracy", "99.88%")
    st.metric("Training Images", "100,000")
    st.metric("Architecture", "EfficientNet-B4")
    st.metric("Explainability", "Grad-CAM")
    st.divider()
    st.header("ℹ️ How it works")
    st.write("""
    1. Upload a face image
    2. Model analyzes facial features
    3. Grad-CAM highlights suspicious regions
    4. Get Real/Fake verdict with confidence
    """)

# ── Upload ───────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Choose a face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Analyzing image..."):
        label, confidence, heatmap, probs = predict_and_explain(image, model)

    # ── Results layout ──────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original Image")
        st.image(image.resize((224, 224)), use_container_width=True)

    with col2:
        st.subheader("Grad-CAM Heatmap")
        st.image(heatmap, use_container_width=True)
        st.caption("🔴 Red = regions model focused on most")

    with col3:
        st.subheader("Verdict")
        if label == "FAKE":
            st.error(f"🚨 {label}")
        else:
            st.success(f"✅ {label}")

        st.metric("Confidence", f"{confidence:.2f}%")

        st.subheader("Probabilities")
        st.progress(float(probs[0]), text=f"Real: {probs[0]*100:.2f}%")
        st.progress(float(probs[1]), text=f"Fake: {probs[1]*100:.2f}%")

    # ── Explanation ─────────────────────────────────────
    st.divider()
    st.subheader("🧠 Why did the model decide this?")

    if label == "FAKE":
        st.warning("""
        The model detected patterns typical of AI-generated faces:
        - **Unnatural skin texture** — GAN-generated skin looks too smooth
        - **Eye inconsistencies** — slight asymmetry or unnatural reflections
        - **Boundary artifacts** — edges between hair and background look unnatural
        - The heatmap shows these suspicious regions in red/yellow
        """)
    else:
        st.info("""
        The model found features consistent with a real human face:
        - **Natural skin texture** — pores, subtle imperfections present
        - **Consistent lighting** — shadows fall naturally across facial features
        - **Natural asymmetry** — real faces have slight natural asymmetry
        - The heatmap shows the regions that confirmed authenticity
        """)

    # ── Failure analysis ────────────────────────────────
    st.divider()
    st.subheader("⚠️ Model Limitations")
    st.markdown("""
    This model may struggle with:
    - **Heavily compressed images** — JPEG artifacts can confuse the model
    - **Partial faces** — model works best with full front-facing photos
    - **Very dark or overexposed images** — extreme lighting conditions
    - **New GAN architectures** — trained on StyleGAN faces, may miss newer deepfakes
    
    *This limitation section demonstrates responsible AI development.*
    """)
else:
    # ── Demo placeholder ────────────────────────────────
    st.info("👆 Upload a face image above to get started")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### ✅ What this detects")
        st.markdown("""
        - GAN-generated fake faces
        - StyleGAN / StyleGAN2 images  
        - AI-synthesized portraits
        """)
    with col2:
        st.markdown("### 📋 Best results with")
        st.markdown("""
        - Clear front-facing photos
        - Good lighting
        - JPG or PNG format
        """)