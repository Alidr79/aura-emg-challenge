"""exp021: input alignment for the CNN — per-channel session scaling (current) vs Euclidean Alignment.

The CNN members are the most valuable part of ensemble B (removing both costs -0.017), although
they are individually the weakest. Their input normalisation is only DIAGONAL: every channel is
divided by its session's median RMS. The tree models got their biggest jump (+0.09) from the full
re-centring of the spatial covariance (nb05). The deep-learning counterpart is
Euclidean Alignment (EA, He & Wu 2019):

    R_s = mean_i x_i x_i^T  over the session's (unlabeled) reference windows
    x_i <- R_s^{-1/2} x_i      (ZCA whitening: keeps channels as close as possible to the originals)

After EA every session's average spatial covariance is the identity, so cross-channel structure
that is specific to a person's anatomy / band placement is removed, not only loudness.
Live mode needs only unlabeled windows of the new user (like the tree models' re-centring).

Compared here from scratch (no external pretraining), 2 seeds, both CV schemes.

Run: python -I -u experiments/exp021_cnn_alignment.py 2>&1 | tee logs/exp021.log
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src.data import ROOT, load, make_train_windows
from src.folds import make_folds
from src.nn import TrainCfg, predict, prepare, session_scale, to_device, train_model
from src.preprocess import notch_mains_all

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))
SEEDS = (0, 1)


def euclidean_align(A, sessions, ref_mask):
    """EMG channels (0-7): whiten each session with its mean covariance (from reference windows).
    IMU channels (8-13): per-session median-RMS scaling as before."""
    A = session_scale(A, sessions, ref_mask)                  # IMU part keeps the old scaling
    E = A[:, :8].astype(np.float64)
    for g in np.unique(sessions):
        i = sessions == g
        C = np.einsum("nct,ndt->cd", E[i & ref_mask], E[i & ref_mask]) / (ref_mask[i].sum() * E.shape[-1])
        w, V = np.linalg.eigh(C)
        W = (V / np.sqrt(np.maximum(w, 1e-12 * w.max()))) @ V.T
        E[i] = np.einsum("cd,ndt->nct", W, E[i])
    A[:, :8] = E.astype(np.float32)
    return A


tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
P = prepare(notch_mains_all(X))
INPUTS = {"session scale (current)": session_scale(P, s, ref), "Euclidean alignment": euclidean_align(P, s, ref)}
log(f"{len(X):,} windows prepared")
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

rows, OOF = {}, {}
for name, A_np in INPUTS.items():
    A = to_device(A_np)
    OOF[name] = {}
    for sch in ("session", "person"):
        o = np.zeros((len(y), 6))
        for seed in SEEDS:
            for k, (trn, va) in enumerate(make_folds(s, sch)):
                vv = va[ref[va]]
                mdl, _ = train_model(A[trn], y[trn], replace(CFG, seed=seed), progress=f"{name[:9]} {sch} s{seed} f{k}")
                o[vv] += predict(mdl, A[vv]) / len(SEEDS)
        OOF[name][sch] = o
        log(f"{name:24s} {sch:7s} argmax F1 {mf1(y[ref], o[ref].argmax(1)):.3f}")
    rows[name] = [mf1(y[ref], OOF[name][sch][ref].argmax(1)) for sch in ("session", "person")]
    del A
    torch.mps.empty_cache()
R = pd.DataFrame(rows, index=["session argmax", "person argmax"]).T
print("\n=== scratch CNN (2 seeds), input alignment ===")
print(R.round(3).to_string())
R.to_csv(ROOT / "experiments/exp021_cnn_alignment.csv")
np.savez(ROOT / "data/processed/oof/cnn_scratch_ea_vs_scale.npz", ref=ref, y=y, s=s,
         **{f"{k}_{sch}": OOF[n][sch] for k, n in zip(("scale", "ea"), INPUTS) for sch in ("session", "person")})
log("done")
