"""Step 3: the final exam, on test scans the model has never seen.

Run from the chestlens folder:
    .venv\\Scripts\\python src\\evaluate.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from metrics import count_mistakes
from model import MODEL_FILE, UNSURE_ABOVE, UNSURE_BELOW, load_trained_model, prepare

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "pneumoniamnist_224.npz"
RESULTS_FILE = ROOT / "docs" / "results.json"


@torch.no_grad()
def get_scores(model, images, zoom=1.0):
    """Pneumonia score from 0 to 1 for each scan, optionally zoomed in first."""
    size = round(224 / zoom)
    edge = (224 - size) // 2
    scores = []
    for batch in images.split(128):
        x = prepare(batch)
        if zoom != 1.0:
            x = x[:, :, edge : edge + size, edge : edge + size]
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        scores.append(torch.sigmoid(model(x).squeeze(1)))
    return torch.cat(scores).cpu().numpy()


def ranking_quality(labels, scores):
    """AUC: how often a random pneumonia scan scores above a random normal one."""
    sick, healthy = scores[labels == 1], scores[labels == 0]
    difference = sick[:, None] - healthy[None, :]
    return float(((difference > 0) + 0.5 * (difference == 0)).mean())


def summarise(labels, scores):
    predictions = (scores >= 0.5).astype(int)
    missed, false_alarms = count_mistakes(labels.tolist(), predictions.tolist())
    sick, healthy = int((labels == 1).sum()), int((labels == 0).sum())
    return {
        "scans": len(labels),
        "pneumonia_scans": sick,
        "normal_scans": healthy,
        "accuracy": 1 - (missed + false_alarms) / len(labels),
        "missed": missed,
        "false_alarms": false_alarms,
        "pneumonia_found": 1 - missed / sick,
        "normal_cleared": 1 - false_alarms / healthy,
        "auc": ranking_quality(labels, scores),
    }


def summarise_with_unsure(labels, scores):
    """The same exam when the model may answer 'not sure', as in the app."""
    unsure = (scores >= UNSURE_ABOVE) & (scores < UNSURE_BELOW)
    result = summarise(labels[~unsure], scores[~unsure])
    return {
        "unsure": int(unsure.sum()),
        "missed": result["missed"],
        "false_alarms": result["false_alarms"],
        "accuracy_when_sure": result["accuracy"],
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trained_model(device)
    print(f"Testing {MODEL_FILE.name} on {device}")

    results = {}
    with np.load(DATA_FILE) as data:
        for split in ["val", "test"]:
            images = torch.from_numpy(data[f"{split}_images"]).to(device)
            labels = data[f"{split}_labels"].flatten()
            scores = get_scores(model, images)
            results[split] = summarise(labels, scores)
            results[split]["with_unsure"] = summarise_with_unsure(labels, scores)

        # Is the model cheating? Zooming in does not make anyone ill, so the
        # answers on the same test scans should hardly change.
        results["zoom_check"] = {
            str(zoom): summarise(labels, get_scores(model, images, zoom))
            for zoom in [1.0, 1.15, 1.3]
        }

    RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
