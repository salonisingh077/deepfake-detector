import torch
import torch.nn as nn
import timm

def build_model(num_classes=2, pretrained=True):
    # Load EfficientNet-B4 pretrained on ImageNet
    model = timm.create_model('efficientnet_b4', pretrained=pretrained)

    # Replace the final classifier with our own 2-class head
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, num_classes)
    )

    return model


if __name__ == "__main__":
    model = build_model()
    print(model.classifier)

    # Test with a dummy input
    dummy = torch.randn(1, 3, 224, 224)
    output = model(dummy)
    print(f"Output shape: {output.shape}")
    print("Model built successfully!")