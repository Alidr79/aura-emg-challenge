"""exp008: why did nb05 (CV +0.09) score LOWER on the LB (0.744 -> 0.682)?

Label-free diagnostics. They use only the test INPUT signals and our own predictions:
no test labels and no overlap/leak information.

1. Adversarial validation per feature block: can a model tell test recordings from train
   recordings? Grouped by recording, so it must find a SYSTEMATIC difference between test
   and train recordings, not just recognise one recording.
2. Per-recording statistics: overall signal power and how far each recording's mean
   covariance lies from the training reference, in total and after per-channel gains are
   removed (= co-activation structure only).
3. Mains interference peaks (50/60 Hz and harmonics/aliases) per recording.
4. Our own predictions per test file: predicted class counts vs. the protocol counts.

Run: python -u experiments/exp008_lb_drop_diagnosis.py 2>&1 | tee logs/exp008.log
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.riemann import (BANDS, cached_covariances, invsqrtm, logm, reference, tangent_at,
                         tangent_features, tangent_frame)

pd.set_option("display.width", 200)


def diag_normalize(C):
    """Remove per-channel gains: C -> D^-1/2 C D^-1/2 (a correlation-like matrix)."""
    d = 1 / np.sqrt(np.diagonal(C, axis1=-2, axis2=-1))
    return C * d[..., :, None] * d[..., None, :]


# ---------------------------------------------------------------- data
tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
Xte, mte = make_test_windows(te)
fte = mte.file_id.values
print(f"train: {len(X):,} windows ({ref.sum()} test-like reference windows) | test: {len(Xte)} actions, "
      f"rows/action min {mte.n.min()} median {int(mte.n.median())}")

covs, covs_te = cached_covariances(X, "train_ok_s01"), cached_covariances(Xte, "test")
F, Fte = cached_extract(X, "train_ok_s01"), cached_extract(Xte, "test")
Fn, Fte_n = session_normalize_ref(F, s, ref), session_normalize_ref(Fte, fte + 100)
M = reference(covs)
TG, TGte = tangent_frame(tangent_at(covs, M), "rg_"), tangent_frame(tangent_at(covs_te, M), "rg_")
TS, TSte = tangent_frame(tangent_features(covs, s, ref)), tangent_frame(tangent_features(covs_te, fte))

# ---------------------------------------------------------------- 1. per-recording statistics
print("\n=== 1. Per-recording statistics (train: reference windows, test: all actions) ===")
P = invsqrtm(M)
Mc = diag_normalize(M)
Pc = invsqrtm(Mc)


def rec_table(C, groups, tag):
    rows = []
    for g in np.unique(groups):
        Cg = C[groups == g]
        R = reference(Cg)
        dist = np.linalg.norm(logm(P @ R @ P), axis=(1, 2))                    # total distance to train mean
        Rc = diag_normalize(R)
        dist_c = np.linalg.norm(logm(Pc @ Rc @ Pc), axis=(1, 2))               # co-activation structure only
        logpow = np.log(np.diagonal(Cg[:, 0], axis1=1, axis2=2)).mean()        # full band, mean log power
        rows.append(dict(rec=f"{tag}{g}", n=len(Cg), logpow=logpow, dist_full=dist[0], dist_full_struct=dist_c[0],
                         dist_mean_bands=dist.mean(), dist_struct_mean_bands=dist_c.mean()))
    return pd.DataFrame(rows)


R_tr = rec_table(covs[ref], s[ref], "train_")
R_te = rec_table(covs_te, fte, "test_")
q = R_tr.describe().loc[["min", "25%", "50%", "75%", "max"]]
print("train sessions (distribution over 28 recordings):")
print(q.round(2).to_string())
print("test files:")
print(R_te.round(2).to_string(index=False))
for c in ["logpow", "dist_mean_bands", "dist_struct_mean_bands"]:
    pct = [(R_tr[c] < v).mean() for v in R_te[c]]
    print(f"  {c:24s} test-file percentile within train sessions: " + " ".join(f"{p:.0%}" for p in pct))

# ---------------------------------------------------------------- 2. adversarial validation per block
print("\n=== 2. Adversarial validation: train recordings vs test recordings (AUC 0.5 = no systematic shift) ===")
blocks = {
    "F raw (absolute hand-crafted)": (F[ref].reset_index(drop=True), Fte),
    "Fn (session z-scored, nb02/nb04)": (Fn[ref].reset_index(drop=True), Fte_n),
    "TG global tangent (nb05, absolute)": (TG[ref].reset_index(drop=True), TGte),
    "TS re-centred tangent (nb05)": (TS[ref].reset_index(drop=True), TSte),
}
gtr, gte = s[ref], fte + 100


def adv_auc(Dtr, Dte, seeds=(0, 1, 2)):
    D = pd.concat([Dtr, Dte], ignore_index=True)
    lab = np.r_[np.zeros(len(Dtr)), np.ones(len(Dte))]
    g = np.r_[gtr, gte]
    aucs = []
    for seed in seeds:
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(D, lab, g):
            if lab[b].min() == lab[b].max():
                continue
            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8,
                                     subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8)
            clf.fit(D.iloc[a], lab[a])
            aucs.append(roc_auc_score(lab[b], clf.predict_proba(D.iloc[b])[:, 1]))
    return np.mean(aucs), np.std(aucs)


for name, (a, b) in blocks.items():
    mu, sd = adv_auc(a, b)
    print(f"  {name:38s} AUC {mu:.3f} ± {sd:.3f}")

print("\n  most shifted single features (standardised mean difference test vs train, |SMD|):")
for name, (a, b) in blocks.items():
    smd = ((b.mean() - a.mean()) / (a.std() + 1e-9)).abs().sort_values(ascending=False)
    print(f"  {name:38s} median |SMD| {smd.median():.2f} | top: "
          + ", ".join(f"{k} {v:.2f}" for k, v in smd.head(4).items()))

# ---------------------------------------------------------------- 3. mains peaks
print("\n=== 3. Mains peaks: dB above neighbouring bins (median over channels) ===")
FREQS = [50, 60, 70, 100, 120]   # 70 = alias of 180 (3rd harmonic of 60); 100 = 2nd of 50 and alias of 150


def peaks(Xs, groups, tag):
    rows = []
    for g in np.unique(groups):
        ps = []
        for i in np.flatnonzero(groups == g):
            e = Xs[i][:, :8]
            if len(e) < 200:
                continue
            f, p = welch(e - e.mean(0), fs=250.0, nperseg=200, axis=0)
            ps.append(p)
        p = np.mean(ps, 0)
        r = {"rec": f"{tag}{g}"}
        for f0 in FREQS:
            k = np.argmin(abs(f - f0))
            nb = (abs(f - f0) >= 3) & (abs(f - f0) <= 8)
            r[f"{f0}Hz"] = np.median(10 * np.log10(p[k] / np.median(p[nb], 0)))
        rows.append(r)
    return pd.DataFrame(rows)


ref_idx = np.flatnonzero(ref)
pk_tr = peaks([X[i] for i in ref_idx], s[ref], "train_")
pk_te = peaks(Xte, fte, "test_")
print("train sessions:")
print(pk_tr.drop(columns="rec").describe().loc[["min", "50%", "max"]].round(1).to_string())
print("test files:")
print(pk_te.round(1).to_string(index=False))

# ---------------------------------------------------------------- 4. our predictions per test file
print("\n=== 4. Predicted class counts per test file (argmax, BEFORE protocol decoding) ===")
pred = {k: np.load(ROOT / f"data/processed/oof/{f}.npz")["test"]
        for k, f in [("nb02 LGBM (Fn)", "lgbm"), ("nb03 CNN", "cnn"), ("nb05 LGBM (Fn+TG+TS)", "lgbm_riemann")]}
for f in np.unique(fte):
    i = fte == f
    k = int(np.ceil(i.sum() / 10))
    print(f"test file {f}: {i.sum()} actions, protocol ≈ rest {i.sum() - 5 * k}, each gesture {k}")
    for name, p in pred.items():
        c = np.bincount(p[i].argmax(1), minlength=6)
        print(f"   {name:22s} " + " ".join(f"{CLASSES[j][:5]:>5s} {c[j]:3d}" for j in range(6))
              + f" | mean max-prob {p[i].max(1).mean():.2f}")
s4 = pd.read_csv(ROOT / "submissions/nb04_ens_protocol.csv").gesture.values
s5 = pd.read_csv(ROOT / "submissions/nb05_riemann_ens_protocol.csv").gesture.values
print("agreement nb04 vs nb05 submission per test file: "
      + " ".join(f"file {f}: {(s4[fte == f] == s5[fte == f]).mean():.0%}" for f in np.unique(fte)))
