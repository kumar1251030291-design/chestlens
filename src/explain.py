"""Heatmap: which parts of the scan pushed the pneumonia score up (Grad-CAM)."""

import torch
from torch.nn import functional as F

from model import prepare


def score_and_heatmap(model, image):
    """Score one grey scan (224, 224) with values 0-255.

    Returns the score from 0 to 1, and a 224 x 224 heatmap from 0 to 1.
    """
    x = prepare(image.unsqueeze(0))

    # Run the model up to its last picture-like layer: a 7 x 7 grid where each
    # square holds 512 numbers describing what the model noticed there.
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    grid = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    raw_score = model.fc(model.avgpool(grid).flatten(1)).squeeze()

    # How much would the score change if each of those numbers grew?
    slopes = torch.autograd.grad(raw_score, grid)[0]
    importance = slopes.mean(dim=(2, 3), keepdim=True)

    # Keep only what pushed the score up, then stretch the grid over the scan.
    heat = F.relu((importance * grid).sum(dim=1, keepdim=True))
    heat = F.interpolate(heat, size=(224, 224), mode="bilinear", align_corners=False)
    heat = heat.squeeze()
    heat = heat / heat.max().clamp(min=1e-8)

    score = torch.sigmoid(raw_score).item()
    # Fade the map for low scores, so a clear scan does not light up.
    return score, (heat * score).detach().cpu()
