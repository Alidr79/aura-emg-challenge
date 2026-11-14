"""Electrode-frame alignment: put every recording into one common spatial frame.

Why. exp027 found that the 8 channels do not mean the same thing for every person: people wear the band
rotated / mirrored / shifted differently (the accelerometer's gravity axis is flipped in 9 of 28 train
recordings), and they keep their own way across their sessions. A model trained on some people then sees a
new person's gesture patterns in "scrambled" channels. Per-session whitening (Euclidean alignment,
Riemannian re-centring) cannot fix this: it removes each session's average covariance, but any ROTATION of
the whitened channels is still free.

What. After re-centring, a window is a symmetric 8x8 tangent matrix T per frequency band. A change of
electrode frame acts on it as a congruence  T -> Q T Q^T  with an orthogonal 8x8 matrix Q (a channel
permutation is the special case of a permutation matrix). We estimate one Q per recording:

  train recordings   WITH labels: generalised Procrustes, i.e. rotate every recording so that its class-mean
                     patterns agree with the consensus of all other recordings (`fit_frames`).
  a new file         WITHOUT labels: "protocol-constrained Procrustes" (`align_candidates`): find the
                     rotation under which the file's windows fit the canonical class templates when exactly
                     the protocol's class counts are assigned (Hungarian), from many starting rotations.
                     The caller then chooses among the candidates (see `soft_pick`).

Only unlabeled windows of the new user are needed, so the step is calibration-free; it is a batch step
over one file (live: a buffer of the windows seen so far) and is disclosed as such.
"""
from __future__ import annotations

import numpy as np

from . import adapt
from .riemann import _IU, _W

N_CH = 8
N_CLS = 6


# ----------------------------------------------------------------------------- tangent vectors <-> matrices
def to_mat(V: np.ndarray, n_bands: int | None = None) -> np.ndarray:
    """(N, n_bands * 36) tangent vectors (as produced by riemann.tangent_features) -> (N, n_bands, 8, 8)."""
    V = np.asarray(V, np.float64)
    n_bands = V.shape[-1] // len(_IU[0]) if n_bands is None else n_bands
    v = V.reshape(len(V), n_bands, -1) / _W
    M = np.zeros((len(V), n_bands, N_CH, N_CH))
    M[..., _IU[0], _IU[1]] = v
    M[..., _IU[1], _IU[0]] = v
    return M


def to_vec(M: np.ndarray) -> np.ndarray:
    """(N, n_bands, 8, 8) symmetric matrices -> (N, n_bands * 36) tangent vectors (norm-preserving)."""
    return (M[..., _IU[0], _IU[1]] * _W).reshape(len(M), -1)


def rotate(T: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Express tangent matrices T (..., 8, 8) in another electrode frame: Q T Q^T."""
    return Q @ T @ Q.T


def dihedral() -> np.ndarray:
    """The 16 ways to turn / mirror a ring of 8 electrodes, as permutation matrices (used as starting points)."""
    out = []
    for flip in (0, 1):
        for k in range(N_CH):
            idx = (np.arange(N_CH) + k) % N_CH
            out.append(np.eye(N_CH)[idx[::-1] if flip else idx])
    return np.stack(out)


# ----------------------------------------------------------------------------- orthogonal Procrustes for symmetric matrices
def _psd_shift(A: np.ndarray) -> np.ndarray:
    lo = np.linalg.eigvalsh(A).min(-1)
    return A + (np.maximum(-lo, 0) + 1e-9)[..., None, None] * np.eye(A.shape[-1])


def congruence_fit(A: np.ndarray, B: np.ndarray, w=None, starts=None, iters: int = 200, tol: float = 1e-9):
    """Orthogonal Q that best maps the symmetric matrices A_k onto B_k:  max_Q  sum_k w_k tr(Q A_k Q^T B_k).

    Shifting A_k and B_k to be positive semi-definite does not move the maximiser but makes the objective
    convex in Q, so the fixed point  Q <- polar(sum_k w_k B_k Q A_k)  increases it monotonically. Several
    starts are run as one batch; the best is returned as (Q, score, start index). `score` is the
    correlation-like value  sum_k w_k <Q A_k Q^T, B_k> / (|A| |B|)  in [-1, 1].
    """
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    w = np.ones(len(A)) if w is None else np.asarray(w, np.float64)
    Ap, Bp = _psd_shift(A), w[:, None, None] * _psd_shift(B)
    Q = np.eye(N_CH)[None].copy() if starts is None else np.array(starts, np.float64)
    prev = np.full(len(Q), -np.inf)
    for _ in range(iters):
        G = np.einsum("kij,sjl,klm->sim", Bp, Q, Ap, optimize=True)
        U, _, Vt = np.linalg.svd(G)
        Q = U @ Vt
        f = np.einsum("sim,sim->s", np.einsum("kij,sjl,klm->sim", Bp, Q, Ap, optimize=True), Q)
        if (f - prev < tol * np.abs(f)).all():
            break
        prev = f
    nA, nB = np.sqrt((w[:, None, None] * A * A).sum()), np.sqrt((w[:, None, None] * B * B).sum())
    score = np.einsum("sim,sim->s", np.einsum("kij,sjl,klm->sim", w[:, None, None] * B, Q, A, optimize=True), Q)
    score = score / (nA * nB + 1e-12)
    j = int(score.argmax())
    return Q[j], float(score[j]), j


def class_means(T: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(n, B, 8, 8) tangent matrices of one recording + labels -> (6, B, 8, 8) class-mean patterns."""
    out = np.zeros((N_CLS,) + T.shape[1:])
    for c in range(N_CLS):
        if (y == c).any():
            out[c] = T[y == c].mean(0)
    return out


# ----------------------------------------------------------------------------- training side: frames from labels
def pattern_agreement(A: np.ndarray, B: np.ndarray) -> float:
    """Correlation-like agreement of two sets of class-mean patterns (6, B, 8, 8)."""
    return float((A * B).sum() / (np.sqrt((A * A).sum() * (B * B).sum()) + 1e-12))


def frame_groups(L: dict, thr: float = 0.6) -> dict:
    """Recordings whose class patterns already agree in the raw channel frame share one frame.

    L: {recording: class-mean patterns}. Single-linkage clusters of the pattern agreement at `thr`
    (two recordings of one person agree at ~0.7-0.9, different people at ~0.2). Purely data-driven:
    no participant information is used. Returns {recording: group id}."""
    ids = list(L)
    grp = {g: k for k, g in enumerate(ids)}
    for a in ids:
        for b in ids:
            if a < b and grp[a] != grp[b] and pattern_agreement(L[a], L[b]) >= thr:
                old, new = grp[b], grp[a]
                grp = {g: (new if v == old else v) for g, v in grp.items()}
    return grp


def fit_frames(T: np.ndarray, y: np.ndarray, sessions: np.ndarray, mask=None, iters: int = 4, starts=None,
               group_thr: float | None = 0.6):
    """Generalised Procrustes over labelled recordings.

    T: (N, B, 8, 8) re-centred tangent matrices, y: labels, sessions: recording id per window,
    mask: windows used for the class means (default all; we pass the reference windows).
    Recordings that already agree in the raw frame form one group (`frame_groups`; group_thr=None: every
    recording on its own). Every group gets the rotation that maps its class-mean patterns onto the mean
    pattern of all OTHER groups; repeated a few times.
    Returns ({recording: Q}, templates (6, B, 8, 8), {recording: agreement with the others}).
    """
    sessions = np.asarray(sessions)
    mask = np.ones(len(y), bool) if mask is None else np.asarray(mask)
    starts = dihedral() if starts is None else starts
    ids = [g for g in np.unique(sessions)]
    Ls = {g: class_means(T[(sessions == g) & mask], y[(sessions == g) & mask]) for g in ids}
    grp = frame_groups(Ls, group_thr) if group_thr is not None else {g: k for k, g in enumerate(ids)}
    gids = sorted(set(grp.values()))
    n = {G: sum(grp[g] == G for g in ids) for G in gids}
    L = {G: np.mean([Ls[g] for g in ids if grp[g] == G], 0) for G in gids}
    Q = {G: np.eye(N_CH) for G in gids}
    score = {}
    for it in range(iters):
        R_all = np.sum([n[H] * rotate(L[H], Q[H]) for H in gids], 0)
        for G in gids:
            R = (R_all - n[G] * rotate(L[G], Q[G])) / max(len(ids) - n[G], 1)
            st = np.concatenate([Q[G][None], starts]) if it < 2 else Q[G][None]
            q, score[G], _ = congruence_fit(L[G].reshape(-1, N_CH, N_CH), R.reshape(-1, N_CH, N_CH), starts=st)
            R_all += n[G] * (rotate(L[G], q) - rotate(L[G], Q[G]))
            Q[G] = q
    templates = np.mean([rotate(Ls[g], Q[grp[g]]) for g in ids], 0)
    return {g: Q[grp[g]] for g in ids}, templates, {g: score[grp[g]] for g in ids}


def apply_frames(T: np.ndarray, sessions: np.ndarray, Q: dict) -> np.ndarray:
    """Rotate every window into the common frame with its recording's Q."""
    out = np.empty_like(T)
    sessions = np.asarray(sessions)
    for g, q in Q.items():
        i = sessions == g
        out[i] = rotate(T[i], q)
    return out


# ----------------------------------------------------------------------------- test side: frames without labels
def align_candidates(T: np.ndarray, templates: np.ndarray, starts: np.ndarray, rounds: int = 10, counts=None):
    """Label-free candidate frames for one file.

    From every start: z <- labels with the protocol's class counts that put each window nearest to its class
    template (Hungarian);  Q <- rotation that maps the resulting class means onto the templates;  repeat.
    Returns a list of (Q, cost) sorted by cost (mean squared distance to the assigned template); near
    duplicates are merged. T: (n, B, 8, 8), templates: (6, B, 8, 8).
    """
    n = len(T)
    counts = adapt.protocol_counts(n) if counts is None else counts
    Lf, Lm = templates.reshape(N_CLS, -1), templates.reshape(-1, N_CH, N_CH)
    wk = np.repeat(counts, T.shape[1]).astype(float)
    out = []
    for Q in starts:
        z_prev = None
        for _ in range(rounds):
            Dm = ((rotate(T, Q).reshape(n, 1, -1) - Lf[None]) ** 2).sum(-1)
            z = adapt.assign(-Dm, counts)
            if z_prev is not None and (z == z_prev).all():
                break
            z_prev = z
            Q = congruence_fit(class_means(T, z).reshape(-1, N_CH, N_CH), Lm, w=wk, starts=Q[None], iters=100)[0]
        Dm = ((rotate(T, Q).reshape(n, 1, -1) - Lf[None]) ** 2).sum(-1)
        cost = float(Dm[np.arange(n), adapt.assign(-Dm, counts)].mean())
        if not any(np.abs(Q - q).max() < 1e-3 for q, _ in out):
            out.append((Q, cost))
    return sorted(out, key=lambda r: r[1])


def frame_from_labels(T: np.ndarray, z: np.ndarray, templates: np.ndarray, starts: np.ndarray):
    """Rotation that maps the class means under (pseudo-)labels z onto the templates. Returns (Q, agreement)."""
    wk = np.repeat(np.bincount(z, minlength=N_CLS), T.shape[1]).astype(float)
    Q, sc, _ = congruence_fit(class_means(T, z).reshape(-1, N_CH, N_CH), templates.reshape(-1, N_CH, N_CH), w=wk, starts=starts)
    return Q, sc


def soft_pick(cand_probs: list[np.ndarray], base_probs: np.ndarray | None = None, beta: float = 1.0, top: int = 3):
    """Choose among candidate frames without labels.

    cand_probs[k]: (n, 6) class probabilities of a classifier trained in the common frame, for the file's
    windows expressed in candidate frame k. base_probs: (n, 6) probabilities of the frame-agnostic ensemble
    (optional anchor). Each candidate is scored by the best protocol-constrained assignment of
        log base_probs + beta * log cand_probs[k]
    and the probabilities of the `top` best candidates are averaged (hedges against a wrong pick).
    Returns (probabilities (n, 6), index order of the candidates by score, scores).
    """
    lg = lambda P: np.log(np.clip(P, 1e-4, 1.0))
    Lb = 0.0 if base_probs is None else lg(base_probs)
    scores = []
    for P in cand_probs:
        S = Lb + beta * lg(P)
        z = adapt.assign(S)
        scores.append(S[np.arange(len(S)), z].mean())
    order = np.argsort(scores)[::-1]
    return np.mean([cand_probs[k] for k in order[:top]], 0), order, np.asarray(scores)
