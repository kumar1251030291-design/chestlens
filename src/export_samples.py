"""Save a few test scans as pictures, so the app can be tried without an X-ray.

Six are picked at random with a fixed seed, not chosen because the model gets
them right. The seventh is the first test scan the model is not sure about, so
the demo can show that answer too.

Run from the chestlens folder:
    .venv\\Scripts\\python src\\export_samples.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import get_scores
from model import UNSURE_ABOVE, UNSURE_BELOW, load_trained_model

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "pneumoniamnist_224.npz"
SAMPLES = ROOT / "web" / "samples"


def main():
    with np.load(DATA_FILE) as data:
        images, labels = data["test_images"], data["test_labels"].flatten()

    rng = np.random.default_rng(seed=1)
    picks = np.concatenate(
        [rng.choice(np.flatnonzero(labels == c), 3, replace=False) for c in (0, 1)]
    )
    rng.shuffle(picks)

    scores = get_scores(load_trained_model(), torch.from_numpy(images[:128]))
    unsure = np.flatnonzero((scores >= UNSURE_ABOVE) & (scores < UNSURE_BELOW))
    picks = np.append(picks, unsure[0])

    SAMPLES.mkdir(parents=True, exist_ok=True)
    answers = []
    for number, index in enumerate(picks, start=1):
        name = f"scan_{number}.png"
        Image.fromarray(images[index]).save(SAMPLES / name)
        answers.append({"file": name, "label": ["normal", "pneumonia"][labels[index]]})
    (SAMPLES / "samples.json").write_text(json.dumps(answers, indent=2) + "\n")
    print(json.dumps(answers))


if __name__ == "__main__":
    main()
