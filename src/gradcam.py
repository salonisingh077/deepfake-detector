import torch
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms
from PIL import Image
from model import build_model

# ── Load model ──────────────────────────────────────────
def load_model(model_path="models/best_model.pth"):
    model = build_model()
    model.load_state_dict(torch.load(model_path,
                          map_location=torch.device("cpu")))
    model.eval()
    return model

# ── Preprocess image ────────────────────────────────────
def preprocess(image: Image.Image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)  # add batch dim

# ── Predict + GradCAM ───────────────────────────────────
def predict_and_explain(image: Image.Image, model):
    # Preprocess
    input_tensor = preprocess(image)

    # Target layer — last conv block of EfficientNet
    target_layer = [model.blocks[-1]]

    # Run GradCAM
    with GradCAM(model=model, target_layers=target_layer) as cam:
        grayscale_cam = cam(input_tensor=input_tensor,
                            targets=None)[0]

    # Get prediction
    with torch.no_grad():
        output = model(input_tensor)
        probs  = torch.softmax(output, dim=1)[0]
        pred   = torch.argmax(probs).item()
        confidence = probs[pred].item() * 100

    # Overlay heatmap on original image
    img_resized = image.resize((224, 224))
    img_array   = np.array(img_resized) / 255.0
    visualization = show_cam_on_image(img_array.astype(np.float32),
                                      grayscale_cam, use_rgb=True)

    label = "FAKE" if pred == 1 else "REAL"
    return label, confidence, visualization, probs.numpy()


if __name__ == "__main__":
    from PIL import Image
    model = load_model()
    print("Model loaded successfully!")

    # Test with a sample image from dataset
    test_img_path = "data/real_vs_fake/real-vs-fake/test/real"
    import os
    sample = os.listdir(test_img_path)[0]
    img = Image.open(os.path.join(test_img_path, sample)).convert("RGB")

    label, confidence, heatmap, probs = predict_and_explain(img, model)
    print(f"Prediction: {label} ({confidence:.2f}% confident)")

    # Save heatmap
    heatmap_img = Image.fromarray(heatmap)
    heatmap_img.save("notebooks/test_heatmap.png")
    print("Heatmap saved to notebooks/test_heatmap.png")