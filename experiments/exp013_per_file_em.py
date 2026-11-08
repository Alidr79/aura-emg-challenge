"""exp013: per-file (per-person) EM adaptation under the protocol counts.

Each test file is ONE person following the protocol (30 rests + k reps of each gesture).
Cross-person errors come from each person's classes sitting in slightly different places.
Within one person, though, the reps of a gesture should resemble each other. Constrained
EM per file:
    z <- Hungarian(base probabilities)                   (current batch layer)
    repeat: mu_c <- mean embedding of the windows currently labelled c (this person)
            score_ic = log p_ic - beta/2 * ||e_i - mu_c||^2
            z <- Hungarian(score)                        (protocol counts)
Embedding e = LDA fitted on the TRAINING folds only (5 dims, ~whitened within-class).

Artefact control: windows close in time share slow drift, and gestures come in time blocks.
Diagnostic: per held-out session, fit a smooth time trend of the embedding on REST windows
only (rests are spread over the whole session), subtract it from all windows, and re-run.
If the gain survives, it comes from EMG patterns, not from drift. (Only possible in CV:
test windows carry no timestamps.)

Run: python -I -u experiments/exp013_per_file_em.py 2>&1 | tee logs/exp013.log
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score

from src.data import CLASSES, ROOT, guided_segments, load, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features, tangent_frame

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)

tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
seg = guided_segments(tr).set_index("seg_id")
t_win = seg.t0.reindex(m.seg_id).to_numpy() + m.offset.to_numpy()          # recording time of each window (s)

Xm = notch_mains_all(X)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
M = reference(C)
BLOCKS = {
    "Fn": session_normalize_ref(F, s, ref).add_prefix("m_"),
    "TG": tangent_frame(tangent_at(C, M), "m_rg_"),
    "TS": tangent_frame(tangent_features(C, s, ref), "m_rt_"),
}
D_all = pd.concat(BLOCKS.values(), axis=1).to_numpy(np.float32)
D_rel = pd.concat([BLOCKS["Fn"], BLOCKS["TS"]], axis=1).to_numpy(np.float32)     # person-relative blocks only
log(f"{len(X):,} windows, features {D_all.shape[1]} (relative-only {D_rel.shape[1]})")

PC = np.load(ROOT / "data/processed/oof/cnn_pretrained_best.npz")
LG = np.load(ROOT / "data/processed/oof/lgbm_riemann_notched.npz")
BASE = {sch: 0.4 * PC[f"oof_{sch}"] + 0.6 * LG[f"oof_{sch}"] for sch in ("session", "person")}   # nb07 blend


def counts(n):
    k = math.ceil(n / 10)
    return np.array([n - 5 * k] + [k] * 5)


def assign(score):
    sl = np.repeat(np.arange(6), counts(len(score)))
    r, c = linear_sum_assignment(-score[:, sl])
    z = np.empty(len(score), int)
    z[r] = sl[c]
    return z


def em(logp, E, beta, iters=20):
    z = assign(logp)
    for _ in range(iters):
        mu = np.stack([E[z == c].mean(0) if (z == c).any() else E.mean(0) for c in range(6)])
        d2 = ((E[:, None, :] - mu[None]) ** 2).sum(-1)
        z_new = assign(logp - 0.5 * beta * d2)
        if (z_new == z).all():
            break
        z = z_new
    return z


def detrend_with_rests(E, t, is_rest, deg=2):
    """Remove a smooth time trend estimated on REST windows only (diagnostic, CV only)."""
    tt = (t - t.mean()) / (t.std() + 1e-9)
    V = np.vander(tt, deg + 1)
    coef, *_ = np.linalg.lstsq(V[is_rest], E[is_rest], rcond=None)
    return E - V @ coef + V[is_rest].mean(0) @ coef


def embeddings(sch, D):
    """LDA fitted on the training folds only -> 5-dim embedding of each held-out eval window."""
    E = np.zeros((len(y), 5), np.float32)
    folds = make_folds(s, sch)

    def fit(trn, va):
        vv = va[ref[va]]
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=5).fit(D[trn], y[trn])
        return vv, lda.transform(D[vv])
    for vv, e in Parallel(n_jobs=7)(delayed(fit)(trn, va) for trn, va in folds):
        E[vv] = e
    return E


mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))
rows = []
for sch in ("session", "person"):
    logp_all = np.log(np.clip(BASE[sch], 1e-6, None))
    for emb_name, D in (("LDA(all features)", D_all), ("LDA(relative features)", D_rel)):
        E = embeddings(sch, D)
        log(f"{sch}: {emb_name} embedding ready")
        for drift in ("as is", "rest-trend removed"):
            for beta in (0.0, 0.1, 0.3, 1.0, 3.0):
                pred = np.zeros(len(y), int)
                for g in np.unique(s):
                    i = np.flatnonzero(ref & (s == g))
                    Ei = E[i] if drift == "as is" else detrend_with_rests(E[i], t_win[i], y[i] == 0)
                    pred[i] = em(logp_all[i], Ei, beta)
                f = f1_score(y[ref], pred[ref], average=None, labels=range(6))
                rows.append({"cv": sch, "embedding": emb_name, "drift": drift, "beta": beta, "macro-F1": f.mean(),
                             **{f"F1 {c}": v for c, v in zip(CLASSES, f)}})
        r = pd.DataFrame(rows)
        r = r[(r.cv == sch) & (r.embedding == emb_name)]
        log(f"{sch} | {emb_name}: " + " | ".join(
            f"{d}: " + " ".join(f"b{b}={v:.3f}" for b, v in zip(g.beta, g['macro-F1'])) for d, g in r.groupby("drift")))

R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments/exp013_per_file_em.csv", index=False)
print("\n=== macro-F1 (beta = 0 is the current Hungarian batch layer) ===")
print(R.pivot_table(index=["cv", "embedding", "drift"], columns="beta", values="macro-F1").round(3).to_string())
best = R[R.beta > 0].sort_values("macro-F1", ascending=False).groupby("cv").head(1)
print("\nper-class F1, best beta per CV vs beta 0:")
for _, b in best.iterrows():
    base = R[(R.cv == b.cv) & (R.embedding == b.embedding) & (R.drift == b.drift) & (R.beta == 0)].iloc[0]
    print(f"{b.cv:7s} {b.embedding} / {b.drift} / beta {b.beta}: " + " ".join(
        f"{c} {base[f'F1 {c}']:.2f}->{b[f'F1 {c}']:.2f}" for c in CLASSES))
