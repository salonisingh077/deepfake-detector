# 🔍 Deepfake Face Detector with Explainable AI

A deep learning system that detects AI-generated (deepfake) faces and visually explains its decisions using Grad-CAM — built with EfficientNet-B4, achieving **99.88% validation accuracy** on 100,000 face images.

## 🎯 Problem Statement

Deepfakes are increasingly used for misinformation, identity fraud, and fake KYC documents. This project builds a classifier that doesn't just say "real" or "fake" — it shows which facial regions influenced that decision, making the model's reasoning transparent.

## 🚀 Live Demo

🔗 [Try it here](https://huggingface.co/spaces/salonisingh/deepfake-detector)

## 📸 How It Works

1. Upload a face image
2. EfficientNet-B4 classifies it as Real or Fake
3. Grad-CAM generates a heatmap showing influential regions
4. Get a confidence score and visual explanation

## 🧠 Model Details

| Metric | Value |
|---|---|
| Architecture | EfficientNet-B4 |
| Training Images | 100,000 |
| Validation Accuracy | 99.88% |
| Explainability | Grad-CAM |
| Framework | PyTorch |

## 🛠️ Tech Stack

- PyTorch and timm for model training
- Grad-CAM for explainable AI
- Streamlit for the web app
- OpenCV for image processing
- Dataset: 140k Real and Fake Faces (Kaggle)

## ⚙️ Setup

git clone https://github.com/salonisingh077/deepfake-detector.git
cd deepfake-detector
pip install -r requirements.txt
streamlit run app.py

## ⚠️ Limitations

- May struggle with heavily compressed images
- Best on clear, front-facing photos
- Trained on StyleGAN faces, may miss newer GAN types

## 👩‍💻 Author

Saloni Singh — [GitHub](https://github.com/salonisingh077)