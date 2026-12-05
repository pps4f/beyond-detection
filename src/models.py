"""Model construction helpers shared by training and evaluation."""

from __future__ import annotations


def build_model(architecture: str, pretrained: bool = False):
    if architecture == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = __import__("torch").nn.Linear(model.fc.in_features, 1)
        return model
    if architecture == "efficientnet_b0":
        import timm
        import torch

        model = timm.create_model("efficientnet_b0", pretrained=pretrained)
        model.classifier = torch.nn.Linear(model.classifier.in_features, 1)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")
