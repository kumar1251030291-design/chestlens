"""Step 4: the web app.

Run from the chestlens folder, then open http://127.0.0.1:8000
    .venv\\Scripts\\python src\\app.py

Scans are analysed on this computer and are not kept.
"""

import base64
import io
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from explain import score_and_heatmap
from model import UNSURE_ABOVE, UNSURE_BELOW, load_trained_model

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
MAX_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000  # refuse absurdly large pictures
warnings.simplefilter("error", Image.DecompressionBombWarning)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_trained_model(device)
app = FastAPI(title="ChestLens")


def read_scan(raw):
    """Turn uploaded bytes into a grey 224 x 224 scan, like the training data."""
    try:
        picture = Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"])
        picture = ImageOps.exif_transpose(picture).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "That picture has too many pixels. Try a smaller one.")
    except Exception:
        raise HTTPException(400, "That file could not be read. Use a PNG or JPEG picture.")

    side = min(picture.size)
    if side < 100:
        raise HTTPException(400, "That picture is too small. Use one at least 100 pixels wide.")
    picture = ImageOps.fit(picture, (224, 224), Image.Resampling.BICUBIC)

    # X-rays are grey. Colourful pictures are something else.
    pixels = np.asarray(picture).astype(int)
    if (pixels.max(axis=2) - pixels.min(axis=2)).mean() > 15:
        raise HTTPException(422, "That looks like a colour photo, not a chest X-ray.")
    return picture.convert("L")


def to_data_url(picture):
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def heat_picture(heat):
    """Amber layer that is see-through where the scan did not matter."""
    layer = np.zeros((224, 224, 4), dtype=np.uint8)
    layer[..., 0] = 255
    layer[..., 1] = (170 - 110 * heat.numpy()).astype(np.uint8)
    layer[..., 2] = 20
    layer[..., 3] = (235 * heat.numpy()).astype(np.uint8)
    return Image.fromarray(layer)


@app.post("/api/analyze")
def analyze(file: UploadFile):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "That file is over 10 MB. Try a smaller one.")
    scan = read_scan(raw)
    score, heat = score_and_heatmap(model, torch.from_numpy(np.array(scan)).to(device))

    if score >= UNSURE_BELOW:
        result = "signs"
    elif score < UNSURE_ABOVE:
        result = "clear"
    else:
        result = "unsure"
    return {
        "result": result,
        "score": score,
        "scan": to_data_url(scan),
        "heatmap": to_data_url(heat_picture(heat)),
    }


@app.get("/api/info")
def info():
    """Test results and sample scans, so the page never has made-up numbers."""
    results = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))
    samples = json.loads((WEB / "samples" / "samples.json").read_text(encoding="utf-8"))
    return {"test": results["test"], "samples": samples}


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


app.mount("/samples", StaticFiles(directory=WEB / "samples"), name="samples")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
