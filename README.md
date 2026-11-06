# Aura: Calibration-Free EMG Challenge

Our work for the Kaggle competition
[vr-calibration-free-emg-challenge-pieeg](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg).

Goal: build a gesture-recognition model for the PiEEG Aura 8-channel wrist sEMG band
(250 Hz) that generalizes to **unseen users without calibration**.

## Layout
```
data/raw/        competition files (git-ignored)
data/processed/  cached features / windows (git-ignored)
src/             reusable code (loading, CV, features, models)
notebooks/       exploration & Kaggle notebooks
experiments/     experiment configs + results log
models/          trained weights (git-ignored)
submissions/     submission files (CSVs git-ignored)
```

## Setup
1. Put `KAGGLE_API_TOKEN=...` in `.env` (git-ignored).
2. `set -a; source .env; set +a`
3. `kaggle competitions download -c $KAGGLE_COMPETITION -p data/raw`

## Experiment log
| ID | Description | CV | Public LB | Notes |
|----|-------------|----|-----------|-------|
