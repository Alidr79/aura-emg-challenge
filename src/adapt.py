"""Unsupervised per-file adaptation: protocol decoding + cross-fitted self-training.

A test file is one person's session (or a few). The global ensemble gives probabilities P for every
window. Two batch-only steps use the file as a whole, never any label:

1. Protocol decoding (Hungarian): the file follows the guided protocol (half rest, equal
   repetitions of every gesture), so assign labels with exactly those counts while maximising
   the summed log-probability.
2. Self-training: inside the file, the repetitions of one gesture resemble each other more than
   they resemble other people's. Train a small classifier ON THIS FILE, using the decoded labels as
   pseudo-labels, and let it vote:
       z      <- Hungarian(log P)
       repeat: Q   <- cross-fitted within-file classifier (a window never sees its own pseudo-label)
               z   <- Hungarian(log P + w * log Q)
   The within-file classifier is a strongly regularised logistic regression on a few whitened
   principal components of the file's own (person-relative) features.

Both steps need only unlabeled windows of the user: in live use, a buffer of the windows seen so
far. They are batch steps and are disclosed as such.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

N_CLS = 6


def protocol_counts(n: int) -> np.ndarray:
    """Expected class counts for a file of n windows that follows the protocol:
    k = ceil(n/10) repetitions of each of the 5 gestures, the rest are rests."""
    k = math.ceil(n / 10)
    return np.array([n - 5 * k] + [k] * 5)


def assign(score: np.ndarray, counts=None) -> np.ndarray:
    """Labels with exactly `counts` of each class that maximise the summed score (Hungarian)."""
    counts = protocol_counts(len(score)) if counts is None else counts
    slots = np.repeat(np.arange(N_CLS), counts)
    r, c = linear_sum_assignment(-score[:, slots])
    z = np.empty(len(score), int)
    z[r] = slots[c]
    return z


def file_embedding(F: np.ndarray, dims: int = 10) -> np.ndarray:
    """Standardise the file's features and keep `dims` whitened principal components (unsupervised)."""
    F = np.asarray(F, np.float64)
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    return PCA(min(dims, len(F) - 2), whiten=True, random_state=0).fit_transform(F)


def within_file_probs(E: np.ndarray, z: np.ndarray, C: float = 0.2, n_split: int = 5, seeds=(0, 1, 2)) -> np.ndarray:
    """Cross-fitted probabilities of a logistic regression trained on this file's pseudo-labels z."""
    Qs = []
    for sd in seeds:
        part = np.random.default_rng(sd).permutation(len(z)) % n_split
        Q = np.full((len(z), N_CLS), 1.0 / N_CLS)
        for k in range(n_split):
            tr, te = part != k, part == k
            if len(np.unique(z[tr])) < 2:
                continue
            m = LogisticRegression(C=C, max_iter=1000).fit(E[tr], z[tr])
            Q[np.ix_(te, m.classes_)] = m.predict_proba(E[te])
        Qs.append(Q)
    return np.clip(np.mean(Qs, 0), 1e-4, 1.0)


def self_train(P: np.ndarray, views: list[np.ndarray] | None = None, w: float = 0.5, iters: int = 3, C: float = 0.2,
               dims=(10, 20), embs: list[np.ndarray] | None = None) -> np.ndarray:
    """Adapt one file. P: (n, 6) ensemble probabilities; views: list of (n, d) feature blocks of the SAME
    windows. The within-file classifier is averaged over every (view, dims) embedding.
    `embs` (optional) passes ready-made embeddings instead of views (used by diagnostics)."""
    L = np.log(np.clip(P, 1e-6, None))
    if embs is None:
        embs = [file_embedding(V, dm) for V in views for dm in dims]
    z = assign(L)
    for _ in range(iters):
        Q = np.mean([within_file_probs(E, z, C) for E in embs], 0)
        z_new = assign(L + w * np.log(Q))
        if (z_new == z).all():
            break
        z = z_new
    return z


def decode_files(P: np.ndarray, groups, views=None, **kw) -> np.ndarray:
    """Per-file decoding: Hungarian only (views=None) or Hungarian + self-training."""
    groups = np.asarray(groups)
    out = np.empty(len(P), int)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        if views is None:
            out[i] = assign(np.log(np.clip(P[i], 1e-9, None)))
        else:
            out[i] = self_train(P[i], [V[i] for V in views], **kw)
    return out
