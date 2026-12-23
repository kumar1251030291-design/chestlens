"""Step 2: teach the model to spot pneumonia.

Run from the chestlens folder:
    .venv\\Scripts\\python src\\train.py

The test scans are never used here. They are saved for the final exam.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import build_model, prepare

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "pneumoniamnist_224.npz"
MODEL_FILE = ROOT / "models" / "chestlens.pt"

EPOCHS = 6  # how many times the model sees every training scan
BATCH_SIZE = 32  # how many scans it looks at before each small correction
LEARNING_RATE = 1e-4  # how big each correction is
SEED = 0  # makes the random choices repeatable


def load_split(data, split, device):
    images = torch.from_numpy(data[f"{split}_images"]).to(device)
    labels = torch.from_numpy(data[f"{split}_labels"]).float().flatten().to(device)
    return images, labels


def random_zoom_and_shift(x):
    """Zoom and move each scan a little, so zoom level is a less useful clue."""
    n = len(x)
    scale = torch.empty(n, device=x.device).uniform_(0.75, 1.1)
    shift = torch.empty(n, 2, device=x.device).uniform_(-0.08, 0.08)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def train_one_epoch(model, images, labels, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    for batch in torch.randperm(len(images), device=images.device).split(BATCH_SIZE):
        x = random_zoom_and_shift(prepare(images[batch]))
        scores = model(x).squeeze(1)  # 1. guess
        loss = loss_fn(scores, labels[batch])  # 2. measure how wrong it was
        optimizer.zero_grad()
        loss.backward()  # 3. find which way to adjust each number
        optimizer.step()  # 4. adjust them slightly
        total_loss += loss.item() * len(batch)
    return total_loss / len(images)


@torch.no_grad()
def check(model, images, labels, loss_fn):
    """Return the loss and accuracy on scans the model is not learning from."""
    model.eval()
    scores = torch.cat([model(prepare(b)).squeeze(1) for b in images.split(128)])
    correct = (scores > 0) == (labels == 1)  # score above 0 means over 50%
    return loss_fn(scores, labels).item(), correct.float().mean().item()


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    with np.load(DATA_FILE) as data:
        train_images, train_labels = load_split(data, "train", device)
        val_images, val_labels = load_split(data, "val", device)

    model = build_model().to(device)

    # Pneumonia scans outnumber normal ones about 3 to 1. This makes each one
    # count less, so both classes matter equally overall.
    normal = (train_labels == 0).sum()
    pneumonia = (train_labels == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=normal / pneumonia)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_images, train_labels, loss_fn, optimizer)
        val_loss, val_accuracy = check(model, val_images, val_labels, loss_fn)

        note = ""
        if val_loss < best_loss:  # keep only the best version
            best_loss = val_loss
            torch.save(model.state_dict(), MODEL_FILE)
            note = "  <- best so far, saved"
        print(
            f"epoch {epoch}/{EPOCHS}  train loss {train_loss:.3f}  "
            f"val loss {val_loss:.3f}  val accuracy {val_accuracy:.1%}  "
            f"({time.time() - start:.0f}s){note}",
            flush=True,
        )


if __name__ == "__main__":
    main()
