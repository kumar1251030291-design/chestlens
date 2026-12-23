# ChestLens

A learning project: train an image model to flag signs of pneumonia in chest
X-rays, and show which part of the scan influenced its answer.

> **Not a medical device.** ChestLens is a student project. Do not use it to
> diagnose anyone or to make medical decisions.

![ChestLens showing a scan with its heatmap](docs/screenshot.jpg)

Upload a chest X-ray and ChestLens will:

- say whether it sees signs of pneumonia, or that it is **not sure**
- show a heatmap of what influenced the answer
- suggest questions to ask a doctor

Scans are analysed on your own computer and not kept.

## Results

Tested once, on 624 scans the model had never seen:

| | Must answer | May say "not sure" (as in the app) |
|---|---|---|
| Pneumonia cases missed | 1 of 390 | 0 |
| False alarms on normal scans | 41 of 234 | 21 |
| Passed to a doctor as "not sure" | - | 75 of 624 |
| Accuracy on the scans it answered | 93.3% | 96.2% |

**Is it cheating?** Pneumonia scans in this dataset looked more zoomed in, which
a model could learn instead of the illness. We trained with random zoom, then
zoomed the test scans in by 15% and 30%: accuracy stayed between 93% and 95%.
This is reassuring but not proof. Full numbers: [results.json](docs/results.json).

## Setup (Windows, NVIDIA GPU)

Run these from this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Download `pneumoniamnist_224.npz` (214 MB) from the
[MedMNIST+ record on Zenodo](https://zenodo.org/records/10519652) and put it in
a folder named `data`. Then:

```powershell
.venv\Scripts\python src\train.py      # train, takes a few minutes on a GPU
.venv\Scripts\python src\evaluate.py   # test on unseen scans
.venv\Scripts\python src\app.py        # then open http://127.0.0.1:8000
```

Retraining can give slightly different results from the ones above.

## How it works

| File | What it does |
|---|---|
| `src/explore_data.py` | Counts the scans and draws some samples |
| `src/model.py` | ResNet-18, pretrained on everyday photos, with a new last layer |
| `src/train.py` | Teaches it to tell pneumonia from normal scans |
| `src/metrics.py`, `src/evaluate.py` | Count its mistakes on unseen scans |
| `src/explain.py` | Makes the heatmap (Grad-CAM) |
| `src/export_samples.py` | Saves the sample scans used in the app |
| `src/app.py`, `web/index.html` | The web app |

The [2-minute pitch](docs/pitch.md) has the demo script and likely questions.

## Data

PneumoniaMNIST at 224 x 224 pixels, from MedMNIST+ (CC BY 4.0): 5,856 chest
X-rays labelled normal or pneumonia.

| Split | Normal | Pneumonia | Total | Pneumonia share |
|---|---|---|---|---|
| Train | 1,214 | 3,494 | 4,708 | 74% |
| Validation | 135 | 389 | 524 | 74% |
| Test | 234 | 390 | 624 | 62% |

![Sample X-rays](docs/sample_xrays.png)

Known limits:

- The scans are of children aged one to five from a single hospital, so results
  may not hold for adults or for other hospitals.
- It only looks for pneumonia, and can miss any other problem.
- It rejects colour photos, but would still score a grey picture that is not a
  chest X-ray.
- There are more pneumonia scans than normal ones, so accuracy alone is
  misleading.

Credits: Yang et al., *MedMNIST v2*, Scientific Data, 2023. Original images:
Kermany et al., *Cell*, 2018.
