"""Riemannian (SPD-matrix) features for EMG: multi-band spatial covariances,
re-centred per person/session and mapped to the tangent space.

Why: every person (and every way of wearing the band) changes the *average*
spatial covariance of the 8 channels: electrode contact, position, anatomy.
Expressing each window's covariance relative to its own session's average,

    C'  =  M_s^{-1/2}  C  M_s^{-1/2},

removes that person-specific "offset" (affine-invariant re-centring, Zanini et
al. 2018, a standard transfer-learning tool in EEG brain-computer interfaces).
log(C') then lives in a flat (Euclidean) space where ordinary classifiers work.

The session mean M_s only needs UNLABELED windows of that person:
  * batch mode (Kaggle test): all actions of a test file
  * live mode: a running mean over the first few windows a new user produces
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt

from .preprocess import FS, filter_emg

# full band (20-115 Hz + 50 Hz notch) + 3 sub-bands. The sub-bands avoid 50 and 60 Hz
# mains; 20-45 and 65-95 match the bands the CNN's learned filters preferred (nb03).
BANDS = {"full": None, "b20_45": (20, 45), "b65_95": (65, 95), "b95_120": (95, 120)}
_SOS = {k: butter(4, v, "bandpass", fs=FS, output="sos") for k, v in BANDS.items() if v}
_IU = np.triu_indices(8)
_W = np.where(_IU[0] == _IU[1], 1.0, np.sqrt(2))  # keeps the tangent-space norm = Frobenius norm


def window_covs(x: np.ndarray, shrink: float = 1e-3) -> np.ndarray:
    """(n_rows, >=8) demeaned window -> (n_bands, 8, 8) shrunk spatial covariances."""
    e = x[:, :8]
    out = []
    for k, v in BANDS.items():
        z = filter_emg(e) if v is None else sosfiltfilt(_SOS[k], e - e.mean(0), axis=0, padlen=min(27, len(e) - 1))
        C = z.T @ z / len(z)
        C += shrink * np.trace(C) / 8 * np.eye(8)
        out.append(C)
    return np.stack(out)


def covariances(X: list[np.ndarray], n_jobs: int = -1) -> np.ndarray:
    """All windows -> (N, n_bands, 8, 8), computed in parallel on all CPU cores."""
    chunks = np.array_split(np.arange(len(X)), 72)
    parts = Parallel(n_jobs=n_jobs)(
        delayed(lambda xs: np.stack([window_covs(x) for x in xs]))([X[i] for i in c]) for c in chunks if len(c))
    return np.concatenate(parts)


def cached_covariances(X: list[np.ndarray], name: str) -> np.ndarray:
    """covariances() with an on-disk cache keyed by name + window_covs code + data fingerprint."""
    key = hashlib.md5((inspect.getsource(window_covs) + str(len(X))
                       + f"{X[0].sum():.6f}{X[-1].sum():.6f}").encode()).hexdigest()[:10]
    p = Path(__file__).resolve().parents[1] / f"data/processed/features/covs_{name}_{key}.npy"
    if p.exists():
        return np.load(p)
    C = covariances(X)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, C)
    return C


def _fn(C, f):
    """Apply a scalar function to the eigenvalues of (a batch of) symmetric matrices."""
    w, V = np.linalg.eigh(C)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def logm(C):
    return _fn(C, np.log)


def expm(S):
    return _fn(S, np.exp)


def invsqrtm(C):
    return _fn(C, lambda w: 1.0 / np.sqrt(w))


def log_euclidean_mean(C: np.ndarray) -> np.ndarray:
    """Mean of SPD matrices along axis 0, computed in the log domain."""
    return expm(logm(C).mean(0))


def reference(covs: np.ndarray, mask=None) -> np.ndarray:
    """Log-Euclidean mean per band of the selected windows -> (n_bands, 8, 8)."""
    return log_euclidean_mean(covs if mask is None else covs[np.asarray(mask)])


def tangent_at(covs: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Map covariances to the tangent space at reference M: log(M^-1/2 C M^-1/2) -> (N, n_bands*36).

    Use a FIXED reference (e.g. the training set's global mean) for the "global" view, so
    train and test windows are mapped identically.
    """
    P = invsqrtm(M)
    return (logm(P[None] @ covs @ P[None])[..., _IU[0], _IU[1]] * _W).reshape(len(covs), -1)


def tangent_features(covs: np.ndarray, groups, ref_mask=None) -> np.ndarray:
    """Re-centre every group (session) at the mean of its own reference windows, then log-map.

    covs: (N, n_bands, 8, 8); groups: (N,) session ids; ref_mask: (N,) windows used for each
    group's mean (default: all). Returns (N, n_bands * 36) tangent vectors.
    """
    groups = np.asarray(groups)
    ref_mask = np.ones(len(covs), bool) if ref_mask is None else np.asarray(ref_mask)
    out = np.empty((len(covs), covs.shape[1] * len(_IU[0])))
    for g in np.unique(groups):
        i = groups == g
        out[i] = tangent_at(covs[i], reference(covs, i & ref_mask))
    return out


def tangent_frame(T: np.ndarray, prefix: str = "rt_") -> pd.DataFrame:
    names = [f"{prefix}{b}_{i}{j}" for b in BANDS for i, j in zip(*_IU)]
    return pd.DataFrame(T, columns=names)
