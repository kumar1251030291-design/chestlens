"""Step 1: look at the data before training anything.

Run from the chestlens folder:
    .venv\\Scripts\\python src\\explore_data.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "pneumoniamnist_224.npz"
OUTPUT_FILE = ROOT / "docs" / "sample_xrays.png"
CLASS_NAMES = ["normal", "pneumonia"]  # label 0, label 1


def print_summary(data):
    """Show how many scans of each class are in each split."""
    for split in ["train", "val", "test"]:
        images = data[f"{split}_images"]
        labels = data[f"{split}_labels"].flatten()
        normal, pneumonia = np.bincount(labels, minlength=2)
        print(
            f"{split:5} {len(images):5} scans, shape {images.shape[1:]}, "
            f"normal {normal}, pneumonia {pneumonia} "
            f"({pneumonia / len(labels):.0%} pneumonia)"
        )


def save_samples(data, per_class=4):
    """Save a picture with a few random training scans from each class."""
    images = data["train_images"]
    labels = data["train_labels"].flatten()
    rng = np.random.default_rng(seed=0)  # fixed seed: same picture every run

    fig, axes = plt.subplots(2, per_class, figsize=(3 * per_class, 6.4))
    for row, name in enumerate(CLASS_NAMES):
        matches = np.flatnonzero(labels == row)
        for ax, index in zip(axes[row], rng.choice(matches, per_class, replace=False)):
            ax.imshow(images[index], cmap="gray")
            ax.set_title(name)
            ax.axis("off")

    fig.tight_layout()
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=90)
    print(f"Saved {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    with np.load(DATA_FILE) as npz:
        data = {key: npz[key] for key in npz.files}
    print_summary(data)
    save_samples(data)
