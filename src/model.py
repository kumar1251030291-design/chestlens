"""The model, and how a scan is prepared for it. Shared by every other script."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "chestlens.pt"

# Between these two scores the app answers "not sure" instead of guessing.
# They were picked before looking at any test results.
UNSURE_ABOVE = 0.1
UNSURE_BELOW = 0.9

# ResNet-18 learned from photos adjusted with these numbers, so our scans must
# be adjusted the same way.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(pretrained=True):
    """ResNet-18 with its last layer swapped for a single pneumonia score."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def prepare(images):
    """Turn grey scans (N, 224, 224) with values 0-255 into model input."""
    x = images.float().div(255).unsqueeze(1)  # 0-1, shape (N, 1, 224, 224)
    x = x.expand(-1, 3, -1, -1)  # copy grey into red, green and blue
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def load_trained_model(device="cpu"):
    """Load the model that train.py saved."""
    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet. Run src\\train.py first.")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device, weights_only=True))
    return model.to(device).eval()
