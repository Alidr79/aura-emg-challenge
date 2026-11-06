"""Loading + windowing that reproduces the test-set format.

Test format (v2): each action = ~1.4 s window, rows in time order, every
signal channel mean-centred per action. Only `label_source == "guided"` rows
in train correspond to test actions.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"

EMG = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
SIG = EMG + IMU
CLASSES = ["rest", "fist", "open", "point", "pinch", "thumb-up"]
CLS2ID = {c: i for i, c in enumerate(CLASSES)}

WIN_S = 1.4        # test window length (s)
MIN_DUR_S = 1.24   # shortest test window observed


def load(split: str) -> pd.DataFrame:
    return pd.read_parquet(PROC / f"{split}.parquet")


def guided_segments(tr: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of one guided label inside one file -> row index ranges."""
    key = tr.file_id.astype(str) + "|" + tr.label.fillna("") + "|" + tr.label_source.fillna("")
    run = (key != key.shift()).cumsum().to_numpy()
    df = pd.DataFrame({"run": run, "idx": np.arange(len(tr)), "t": tr.t.to_numpy()})
    keep = (tr.label_source == "guided").to_numpy() & tr.label.notna().to_numpy()
    g = df[keep].groupby("run")
    seg = g.agg(start=("idx", "min"), end=("idx", "max"), t0=("t", "min"), t1=("t", "max"))
    seg["end"] += 1  # exclusive
    seg["file_id"] = tr.file_id.to_numpy()[seg.start]
    seg["label"] = tr.label.to_numpy()[seg.start]
    seg["dur"] = seg.t1 - seg.t0
    seg = seg.reset_index(drop=True)
    seg.index.name = "seg_id"
    return seg.reset_index()


def _demean(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0, keepdims=True)).astype(np.float32)


def make_train_windows(tr: pd.DataFrame, win: float = WIN_S, stride: float = 0.2,
                       min_dur: float = MIN_DUR_S):
    """Slide `win`-second windows over each guided segment (never crossing a
    segment or file boundary). Segments shorter than `win` but >= `min_dur`
    yield one window covering the whole segment.

    Returns (X, meta): X is a list of (n_rows, 14) float32 arrays, demeaned per
    window like the test set; meta has file_id, seg_id, label, y, offset (s from
    segment start), rel_pos (offset / (dur - win), 0=onset .. 1=end).
    """
    sig = tr[SIG].to_numpy(np.float64)
    t = tr.t.to_numpy()
    X, rows = [], []
    for s in guided_segments(tr).itertuples():
        if s.dur < min_dur:
            continue
        ts = t[s.start:s.end]
        span = max(s.dur - win, 0.0)
        offsets = np.arange(0.0, span + 1e-9, stride) if span > 0 else np.array([0.0])
        for off in offsets:
            a = s.start + np.searchsorted(ts, s.t0 + off, "left")
            b = s.start + np.searchsorted(ts, s.t0 + off + win, "right")
            X.append(_demean(sig[a:b]))
            rows.append((s.file_id, s.seg_id, s.label, CLS2ID[s.label], off,
                         off / span if span > 0 else 0.0, b - a))
    meta = pd.DataFrame(rows, columns=["file_id", "seg_id", "label", "y", "offset", "rel_pos", "n"])
    return X, meta


def make_test_windows(te: pd.DataFrame):
    """Test actions in submission-friendly order. Already demeaned by the host;
    we re-demean in float32 for consistency (no-op up to rounding)."""
    X, rows = [], []
    for aid, d in te.groupby("action_id", sort=True):
        X.append(_demean(d[SIG].to_numpy(np.float64)))
        rows.append((aid, d.file_id.iloc[0], len(d)))
    return X, pd.DataFrame(rows, columns=["action_id", "file_id", "n"])


def to_fixed(X, length: int = 336) -> np.ndarray:
    """Center-crop / zero-pad (zero == window mean) to (N, length, C)."""
    out = np.zeros((len(X), length, X[0].shape[1]), np.float32)
    for i, x in enumerate(X):
        n = len(x)
        if n >= length:
            s = (n - length) // 2
            out[i] = x[s:s + length]
        else:
            s = (length - n) // 2
            out[i, s:s + n] = x
    return out
