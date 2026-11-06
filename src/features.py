"""Hand-crafted window features (EMG + IMU), extracted in parallel and cached.

Every feature is computed on a single 1.4 s window, so the same code runs on
train windows and on test actions.

Feature-name prefixes (used to select groups):
    hp_   EMG band-passed 20–115 Hz (+50 Hz notch): the muscle band
    lf_   EMG < 20 Hz: drift / motion artifacts
    imu_  accelerometer + gyroscope
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt

from .preprocess import FS, filter_emg

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/features"

N_JOBS = os.cpu_count()  # 18 on M5 Max (6 P + 12 E); feature extraction is embarrassingly parallel

_SOS_LP = butter(4, 20, "lowpass", fs=FS, output="sos")
_IU = np.triu_indices(8, 1)
_BANDS = [(20, 35), (35, 50), (50, 70), (70, 90), (90, 115)]
_IMU_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
EPS = 1e-6


def _log(x):
    return np.log(np.asarray(x) + EPS)


def window_features(x: np.ndarray) -> dict:
    """x: (n_rows, 14) demeaned window [ch1..ch8, ax, ay, az, gx, gy, gz]."""
    d: dict[str, float] = {}
    e = x[:, :8]
    n = len(e)
    ef = filter_emg(e)

    # --- amplitude: per-channel log-RMS, relative pattern, overall level
    lr = _log(np.sqrt(np.mean(ef**2, 0)))
    lvl = lr.mean()
    d["hp_level"] = lvl
    for k in range(8):
        d[f"hp_logrms_{k}"] = lr[k]
        d[f"hp_pat_{k}"] = lr[k] - lvl

    # --- shape / frequency per channel (amplitude-invariant)
    rms = np.sqrt(np.mean(ef**2, 0)) + EPS
    de = np.diff(ef, axis=0)
    dde = np.diff(de, axis=0)
    wl = np.mean(np.abs(de), 0) / rms                       # waveform length / RMS
    zc = np.mean(np.signbit(ef[1:]) != np.signbit(ef[:-1]), 0)  # zero-crossing rate
    mob = np.sqrt(np.var(de, 0) / (np.var(ef, 0) + EPS))      # Hjorth mobility (~ mean frequency)
    comp = np.sqrt(np.var(dde, 0) / (np.var(de, 0) + EPS)) / (mob + EPS)  # Hjorth complexity
    for k in range(8):
        d[f"hp_wl_{k}"] = wl[k]
        d[f"hp_zc_{k}"] = zc[k]
        d[f"hp_mob_{k}"] = mob[k]
        d[f"hp_comp_{k}"] = comp[k]

    # --- relative band powers (channel-averaged), via FFT of the whole window
    spec = np.abs(np.fft.rfft(ef * np.hanning(n)[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(n, 1 / FS)
    p = spec.mean(1)
    p = p / (p.sum() + EPS)
    for lo, hi in _BANDS:
        d[f"hp_band_{lo}"] = p[(f >= lo) & (f < hi)].sum()
    d["hp_centroid"] = (f * p).sum()

    # --- spatial structure: channel-channel correlations
    c = np.corrcoef(ef.T)
    for j, v in enumerate(c[_IU]):
        d[f"hp_corr_{j}"] = v

    # --- temporal profile: log energy per quarter (relative to window), captures onset bursts
    q = np.array_split(np.arange(n), 4)
    ql = np.array([_log(np.sqrt(np.mean(ef[i] ** 2))) for i in q])
    for j, v in enumerate(ql - ql.mean()):
        d[f"hp_q{j}"] = v
    d["hp_halfratio"] = ql[2:].mean() - ql[:2].mean()

    # --- low-frequency EMG (< 20 Hz)
    el = sosfiltfilt(_SOS_LP, e - e.mean(0), axis=0, padlen=min(27, n - 1))
    ll = _log(el.std(0))
    for k in range(8):
        d[f"lf_logstd_{k}"] = ll[k]
        d[f"lf_pat_{k}"] = ll[k] - ll.mean()
    cl = np.corrcoef(el.T)
    for j, v in enumerate(cl[_IU]):
        d[f"lf_corr_{j}"] = v

    # --- IMU: variability + direction of motion inside the window
    imu = x[:, 8:]
    m4 = max(n // 4, 1)
    for k, nm in enumerate(_IMU_NAMES):
        s = imu[:, k]
        d[f"imu_logstd_{nm}"] = _log(s.std())
        d[f"imu_range_{nm}"] = s.max() - s.min()
        d[f"imu_first_{nm}"] = s[:m4].mean()
        d[f"imu_last_{nm}"] = s[-m4:].mean()
    d["imu_acc_logmag"] = _log(np.linalg.norm(imu[:, :3].std(0)))
    d["imu_gyr_logmag"] = _log(np.linalg.norm(imu[:, 3:].std(0)))
    return d


def _chunk(xs):
    return [window_features(x) for x in xs]


def extract(X: list[np.ndarray], n_jobs: int = N_JOBS) -> pd.DataFrame:
    """Parallel feature extraction (processes, chunked to amortize overhead)."""
    chunks = np.array_split(np.arange(len(X)), n_jobs * 4)
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_chunk)([X[i] for i in c]) for c in chunks if len(c)
    )
    return pd.DataFrame([r for part in out for r in part])


def cached_extract(X: list[np.ndarray], name: str, n_jobs: int = N_JOBS) -> pd.DataFrame:
    """extract() with an on-disk parquet cache keyed by name + data fingerprint + this file's code."""
    h = hashlib.md5()
    h.update(Path(__file__).read_bytes())
    h.update(str(len(X)).encode())
    for x in X[:: max(len(X) // 200, 1)]:
        h.update(np.ascontiguousarray(x[:5]).tobytes())
    path = CACHE / f"{name}_{h.hexdigest()[:10]}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    F = extract(X, n_jobs)
    CACHE.mkdir(parents=True, exist_ok=True)
    F.to_parquet(path, index=False)
    return F


def session_normalize_ref(F: pd.DataFrame, groups, ref_mask=None) -> pd.DataFrame:
    """Z-score every feature within its session, using statistics from the session's
    *reference* windows only (train: one test-like window per segment; test: all
    actions of the file). This keeps train and test normalised the same way even
    though train sessions contain many more (overlapping) windows."""
    groups = np.asarray(groups)
    ref_mask = np.ones(len(F), bool) if ref_mask is None else np.asarray(ref_mask)
    g = pd.Series(groups, index=F.index)
    mu = F[ref_mask].groupby(g[ref_mask]).mean()
    sd = F[ref_mask].groupby(g[ref_mask]).std().replace(0, 1).fillna(1)
    return (F - mu.loc[groups].values) / (sd.loc[groups].values + 1e-9)


def session_normalize(F: pd.DataFrame, groups) -> pd.DataFrame:
    """Z-score every feature within its session (file). Unsupervised: valid on test files too."""
    g = pd.Series(np.asarray(groups), index=F.index)
    mu = F.groupby(g).transform("mean")
    sd = F.groupby(g).transform("std").fillna(0)
    return (F - mu) / (sd + 1e-9)
