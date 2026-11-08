"""External EMG datasets (CC BY 4.0) converted to OUR format for pretraining.

Both datasets allow commercial use (CC BY 4.0) and must be disclosed publicly before the
deadline if used in the final solution (competition rules).

- EMG-EPN-612 (Zenodo 10.5281/zenodo.4421500, v2.1): 612 people, Myo armband
  (8 ch, forearm, 200 Hz), 5 s recordings; classes noGesture, fist, open, pinch, waveIn,
  waveOut. Gesture recordings carry `groundTruthIndex` = [start, end] of the movement.
- GRABMyo 1.1.0 (PhysioNet 10.13026/89dm-f662): 43 people x 3 days, 2048 Hz, 5 s trials of
  17 gestures. Electrodes form rings around the arm. Bipolar channel = ring i minus the
  electrode 2 cm further along the arm. Forearm: 2 rings x 8 -> 8 bipolar channels.
  Wrist: 2 rings x 6 -> 6 bipolar channels, interpolated around the circle to 8.

Every window becomes (350 samples, 8 EMG channels) at 250 Hz, i.e. 1.4 s like ours, then goes
through the SAME preprocessing as our data: notch_mains -> filter_emg -> centre crop to 320.
Only signals and gesture labels are read: no participant information (EPN files contain
names; they are never accessed).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from .preprocess import filter_emg, notch_mains

ROOT = Path(__file__).resolve().parents[1]
EPN_DIR = ROOT / "data/external/epn612/EMG-EPN612 Dataset"
GRAB_DIR = ROOT / "data/external/grabmyo/gesture-recognition-and-biometrics-electromyogram-grabmyo-1.1.0"
WIN = 350                     # 1.4 s at 250 Hz

EPN_CLASSES = ["noGesture", "fist", "open", "pinch", "waveIn", "waveOut"]
GRAB_CLASSES = ["Lateral Prehension", "Thumb Adduction", "Thumb and Little Finger Opposition",
                "Thumb and Index Finger Opposition", "Thumb and Index Finger Extension",
                "Thumb and Little Finger Extension", "Index and Middle Finger Extension",
                "Little Finger Extension", "Index Finger Extension", "Thumb Finger Extension",
                "Wrist Extension", "Wrist Flexion", "Forearm Supination", "Forearm Pronation",
                "Hand Open", "Hand Close", "Rest"]          # MotionSequence.txt order = gesture1..17
# closest analogue of each of OUR classes (rest, fist, open, point, pinch, thumb-up)
OURS_IN_EPN = {"rest": "noGesture", "fist": "fist", "open": "open", "pinch": "pinch"}
OURS_IN_GRAB = {"rest": "Rest", "fist": "Hand Close", "open": "Hand Open", "point": "Index Finger Extension",
                "pinch": "Thumb and Index Finger Opposition", "thumb-up": "Thumb Finger Extension"}


# ------------------------------------------------------------------------------------ EPN-612
def _epn_user(path: Path):
    d = json.load(open(path))
    X, rows = [], []
    for part in ("trainingSamples", "testingSamples"):
        for smp in d.get(part, {}).values():
            g = smp.get("gestureName")
            if g not in EPN_CLASSES:          # unlabeled (hidden benchmark half)
                continue
            emg = np.stack([smp["emg"][f"ch{c}"] for c in range(1, 9)], 1).astype(np.float64)   # (n, 8) at 200 Hz
            n, L = len(emg), 280                                                              # 1.4 s at 200 Hz
            gt = smp.get("groundTruthIndex")
            c = (int(gt[0]) + int(gt[1])) // 2 if (g != "noGesture" and gt) else n // 2       # centre on the movement
            a = int(np.clip(c - L // 2, 0, max(n - L, 0)))
            w = resample_poly(emg[a:a + L], 5, 4, axis=0)                                     # 200 -> 250 Hz
            if len(w) < WIN:
                w = np.pad(w, ((0, WIN - len(w)), (0, 0)))
            X.append(w[:WIN].astype(np.float32))
            rows.append((f"epn_{path.parent.parent.name}_{path.stem}", g))
    return X, rows


def load_epn612(n_jobs: int = -1):
    files = sorted(EPN_DIR.glob("*JSON/user*/user*.json"))
    parts = Parallel(n_jobs=n_jobs)(delayed(_epn_user)(f) for f in files)
    X = np.stack([x for p in parts for x in p[0]])
    meta = pd.DataFrame([r for p in parts for r in p[1]], columns=["session", "gesture"])
    meta["dataset"], meta["view"] = "epn612", "forearm"
    meta["y"] = meta.gesture.map({g: i for i, g in enumerate(EPN_CLASSES)})
    return X, meta


# ------------------------------------------------------------------------------------ GRABMyo
def ring_interp(b: np.ndarray, n_out: int = 8) -> np.ndarray:
    """(n, k) channels evenly spaced around a ring -> (n, n_out) by linear interpolation on the circle."""
    k = b.shape[1]
    q = np.arange(n_out) * k / n_out
    k0 = np.floor(q).astype(int)
    f = q - k0
    return b[:, k0] * (1 - f) + b[:, (k0 + 1) % k] * f


def _grab_chunk(paths):
    import wfdb
    X, rows = [], []
    for p in paths:
        r = wfdb.rdrecord(str(p))
        sig, names = r.p_signal, r.sig_name
        col = {nm: i for i, nm in enumerate(names)}
        fore = sig[:, [col[f"F{i}"] for i in range(1, 9)]] - sig[:, [col[f"F{i}"] for i in range(9, 17)]]
        wrist = ring_interp(sig[:, [col[f"W{i}"] for i in range(1, 7)]] - sig[:, [col[f"W{i}"] for i in range(7, 13)]])
        parts = p.name.split("_")                       # session1_participant1_gesture16_trial1
        sess, subj, g = parts[0], parts[1], int(parts[2].replace("gesture", ""))
        for view, b in (("forearm", fore), ("wrist", wrist)):
            z = resample_poly(b, 125, 1024, axis=0)     # 2048 -> 250 Hz: 1250 samples for 5 s
            for a in range(125, len(z) - WIN + 1, 125):  # skip the first 0.5 s, then every 0.5 s
                X.append(z[a:a + WIN].astype(np.float32))
                rows.append((f"grab_{subj}_{sess}_{view}", GRAB_CLASSES[g - 1], view))
    return X, rows


def load_grabmyo(n_jobs: int = -1):
    recs = sorted(p.with_suffix("") for p in GRAB_DIR.glob("Session*/session*_participant*/*.hea"))
    chunks = np.array_split(np.arange(len(recs)), 256)
    parts = Parallel(n_jobs=n_jobs)(delayed(_grab_chunk)([recs[i] for i in c]) for c in chunks if len(c))
    X = np.stack([x for p in parts for x in p[0]])
    meta = pd.DataFrame([r for p in parts for r in p[1]], columns=["session", "gesture", "view"])
    meta["dataset"] = "grabmyo"
    meta["y"] = meta.gesture.map({g: i for i, g in enumerate(GRAB_CLASSES)})
    return X, meta


# ------------------------------------------------------------------------------------ preprocessing
def _prep_emg_chunk(xs, L):
    out = np.zeros((len(xs), 8, L), np.float32)
    for i, x in enumerate(xs):
        z = filter_emg(notch_mains(x, n_emg=8)).T          # same filters as our pipeline -> (8, n)
        s = (z.shape[1] - L) // 2
        out[i] = z[:, s:s + L]
    return out


def prepare_emg(X: np.ndarray, L: int = 320, n_jobs: int = -1) -> np.ndarray:
    """(N, 350, 8) external windows -> (N, 8, L): notch_mains, band-pass + 50 Hz notch, centre crop."""
    chunks = np.array_split(np.arange(len(X)), 256)
    parts = Parallel(n_jobs=n_jobs)(delayed(_prep_emg_chunk)(X[c], L) for c in chunks if len(c))
    return np.concatenate(parts)


def balanced_reference(meta: pd.DataFrame, rest_label: str, seed: int = 0) -> np.ndarray:
    """Reference windows for per-session scaling: all rest windows + as many random gesture windows,
    mimicking our protocol (~50% rest). Plain 'all windows' would be ~85-95% gestures."""
    rng = np.random.default_rng(seed)
    ref = np.zeros(len(meta), bool)
    for _, g in meta.groupby("session"):
        rest = g.index[g.gesture == rest_label].to_numpy()
        gest = g.index[g.gesture != rest_label].to_numpy()
        ref[rest] = True
        ref[rng.choice(gest, min(len(rest), len(gest)), replace=False)] = True
    return ref
