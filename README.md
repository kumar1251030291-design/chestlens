# ChestLens

A learning project: train an image model to flag signs of pneumonia in chest
X-rays, and show which part of the scan influenced its answer.

> **Not a medical device.** ChestLens is a student project. Do not use it to
> diagnose anyone or to make medical decisions.

## Status

- [x] Project setup
- [ ] Look at the data
- [ ] Train the model
- [ ] Test it, including how many pneumonia cases it misses
- [ ] Heatmap showing what influenced the model
- [ ] Web app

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
.venv\Scripts\python src\explore_data.py
```

## Data

PneumoniaMNIST at 224 x 224 pixels, from MedMNIST+ (CC BY 4.0): 5,856 chest
X-rays labelled normal or pneumonia.

Known limits:

- The scans are of children aged one to five from a single hospital, so results
  may not hold for adults or for other hospitals.
- There are more pneumonia scans than normal ones, so accuracy alone is
  misleading.

Credits: Yang et al., *MedMNIST v2*, Scientific Data, 2023. Original images:
Kermany et al., *Cell*, 2018.
