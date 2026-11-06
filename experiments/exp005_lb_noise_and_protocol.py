"""exp005: (A) how noisy is the public LB?  (B) can the known recording protocol fix our predictions?

(A) LB noise. Simulate "public leaderboards" from our session-CV out-of-fold
    predictions: draw 5 sessions (like the 5 test files), keep a random fraction
    of their test-like windows (the public split), and score two models on the
    same subset. The spread of (ens - lgbm) shows whether a -0.005 LB change
    means anything.

(B) Protocol. Every session has exactly 6 reps of each of the 5 gestures (30
    gesture windows) and the rest of its test-like windows are `rest`. Instead of
    taking the argmax per window, choose labels per session so that the class
    counts match the protocol:
      - prior matching (Sinkhorn): rescale class probabilities until the expected
        counts match, then argmax
      - hard assignment (Hungarian): give exactly 6 windows to each gesture,
        choosing the assignment with maximal total log-probability.

(C) Test file 3 has 110 actions, about 2 sessions. Do its windows split into 2
    groups (people)? Checked by clustering session-fingerprint features, after
    first validating that clustering on merged pairs of train sessions.

Run: python -u experiments/exp005_lb_noise_and_protocol.py 2>&1 | tee logs/exp005.log
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract

OOF = ROOT / "data/processed/oof"
L, C = np.load(OOF / "lgbm.npz"), np.load(OOF / "cnn.npz")
ref, y, s = L["ref"], L["y"], L["s"]
assert (C["ref"] == ref).all() and (C["y"] == y).all()
W = 0.45
P = {
    "lgbm": {"session": L["oof_session"], "person": L["oof_person"], "test": L["test"]},
    "cnn": {"session": C["oof_session"], "person": C["oof_person"], "test": C["test"]},
}
P["ens"] = {k: W * P["cnn"][k] + (1 - W) * P["lgbm"][k] for k in ("session", "person", "test")}
sessions = np.unique(s)
mf1 = lambda yt, yp: f1_score(yt, yp, average="macro", labels=range(6))

# ---------------------------------------------------------------- (A) LB noise
print("== (A) how noisy is a public LB built from 5 sessions? ==")
rng = np.random.default_rng(0)
for frac in (0.3, 0.5):
    rows = []
    for _ in tqdm(range(2000), desc=f"bootstrap public={frac:.0%}", mininterval=1):
        ss = rng.choice(sessions, 5, replace=False)
        idx = np.flatnonzero(ref & np.isin(s, ss))
        idx = rng.choice(idx, int(len(idx) * frac), replace=False)
        a = mf1(y[idx], P["lgbm"]["session"][idx].argmax(1))
        b = mf1(y[idx], P["ens"]["session"][idx].argmax(1))
        rows.append((a, b, b - a))
    r = np.array(rows)
    print(f"public≈{frac:.0%} of test (~{int(348 * frac)} actions): F1 sd = {r[:, 0].std():.3f} | "
          f"ens−lgbm: mean {r[:, 2].mean():+.3f}, sd {r[:, 2].std():.3f}, "
          f"P(ens scores ≤ lgbm − 0.005) = {(r[:, 2] <= -0.005).mean():.2f}")


# ---------------------------------------------------------------- (B) protocol post-processing
def counts_for(n, k=6):
    """protocol: k reps of each gesture, the remaining windows are rest."""
    rest = max(n - 5 * k, 0)
    c = np.array([rest] + [k] * 5)
    if c.sum() != n:  # fewer windows than 5k: shrink gestures evenly
        c = np.round(np.array([0] + [n / 5] * 5)).astype(int); c[1] += n - c.sum()
    return c


def sinkhorn_argmax(p, counts, iters=100):
    q = np.clip(p, 1e-9, None).copy()
    for _ in range(iters):
        q *= (counts / q.sum(0))[None]
        q /= q.sum(1, keepdims=True)
    return q.argmax(1)


def hungarian(p, counts):
    slots = np.repeat(np.arange(6), counts)
    cost = -np.log(np.clip(p, 1e-9, None))[:, slots]
    r, c = linear_sum_assignment(cost)
    out = np.empty(len(p), int); out[r] = slots[c]
    return out


def postprocess(p, groups, method, k_of=lambda g, n: 6):
    pred = p.argmax(1).copy()
    if method == "argmax":
        return pred
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        cnt = counts_for(len(i), k_of(g, len(i)))
        pred[i] = sinkhorn_argmax(p[i], cnt) if method == "sinkhorn" else hungarian(p[i], cnt)
    return pred


print("\n== (B) protocol-aware decoding (macro-F1 on test-like windows) ==")
res = []
for model in ("lgbm", "cnn", "ens"):
    for scheme in ("session", "person"):
        for method in ("argmax", "sinkhorn", "hungarian"):
            pred = postprocess(P[model][scheme][ref], s[ref], method)
            res.append((model, scheme, method, mf1(y[ref], pred)))
R = pd.DataFrame(res, columns=["model", "cv", "decoding", "f1"]).pivot_table(index=["model", "decoding"], columns="cv", values="f1")
print(R.round(3).to_string())
ens_h = postprocess(P["ens"]["session"][ref], s[ref], "hungarian")
print("per-class F1, ens + hungarian (session CV):",
      dict(zip(CLASSES, f1_score(y[ref], ens_h, average=None).round(2))))

# ---------------------------------------------------------------- (C) is test file 3 two sessions?
print("\n== (C) does test file 3 contain two sessions? ==")
tr = load("train"); X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]; m = m[ok].reset_index(drop=True)
F = cached_extract(X, "train_ok_s01")
te = load("test"); Xte, mte = make_test_windows(te)
Fte = cached_extract(Xte, "test")
fp_cols = [c for c in F.columns if c.startswith(("hp_logrms_", "lf_logstd_", "hp_corr_", "lf_corr_"))]


def split2(Fsub):
    Z = StandardScaler().fit_transform(Fsub[fp_cols])
    return KMeans(2, n_init=20, random_state=0).fit_predict(Z)


# validate on merged pairs of train sessions (test-like windows only)
rng = np.random.default_rng(1); aris = []
for _ in range(60):
    a, b = rng.choice(sessions, 2, replace=False)
    i = np.flatnonzero(ref & np.isin(s, [a, b]))
    aris.append(adjusted_rand_score(s[i], split2(F.iloc[i])))
aris = np.array(aris)
print(f"train pairs merged → 2-means recovers the sessions: ARI median {np.median(aris):.2f}, "
      f"≥0.8 in {(aris >= 0.8).mean():.0%} of pairs (1.0 = perfect split)")
# same check for pairs of the SAME person (harder)
same = [c for c in [[1, 5, 12, 14], [2, 27, 28], [17, 18, 26], [3, 20], [4, 21], [6, 25], [7, 19], [9, 13], [10, 24], [11, 23], [15, 16]]]
aris_same = []
for c in same:
    i = np.flatnonzero(ref & np.isin(s, c[:2]))
    aris_same.append(adjusted_rand_score(s[i], split2(F.iloc[i])))
print(f"same-person pairs: ARI median {np.median(aris_same):.2f}")

for f in sorted(mte.file_id.unique()):
    i = np.flatnonzero(mte.file_id.values == f)
    lab = split2(Fte.iloc[i])
    # how separated are the two clusters? (silhouette-like ratio of between/within distances)
    Z = StandardScaler().fit_transform(Fte.iloc[i][fp_cols])
    cen = np.stack([Z[lab == k].mean(0) for k in (0, 1)])
    within = np.mean([np.linalg.norm(Z[lab == k] - cen[k], axis=1).mean() for k in (0, 1)])
    between = np.linalg.norm(cen[0] - cen[1])
    print(f"test file {f}: n={len(i):3d} → cluster sizes {np.bincount(lab).tolist()}, between/within distance = {between / within:.2f}")

# reference: between/within for single train sessions and merged pairs
def bw(i):
    lab = split2(F.iloc[i]); Z = StandardScaler().fit_transform(F.iloc[i][fp_cols])
    cen = np.stack([Z[lab == k].mean(0) for k in (0, 1)])
    return np.linalg.norm(cen[0] - cen[1]) / np.mean([np.linalg.norm(Z[lab == k] - cen[k], axis=1).mean() for k in (0, 1)])
single = [bw(np.flatnonzero(ref & (s == a))) for a in sessions]
pairs = [bw(np.flatnonzero(ref & np.isin(s, rng.choice(sessions, 2, replace=False)))) for _ in range(30)]
print(f"reference between/within: single train session median {np.median(single):.2f} | merged pair median {np.median(pairs):.2f}")
