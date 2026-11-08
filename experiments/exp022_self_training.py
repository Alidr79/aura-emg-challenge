"""exp022: unsupervised per-file adaptation on top of the ensemble — self-training under protocol counts.

exp020 showed where the headroom is: for KNOWN people (session CV, the LB proxy) even a model trained
on the same session's true labels adds only ~+0.04 to the ensemble; for NEW people (person CV, the
live check) it adds ~+0.13. Unsupervised adaptation to each file is the way to collect part of that.

Methods (all label-free; batch steps over one test file):
  Hungarian only      protocol decoding (current submission)
  EM (exp013)         re-estimate class centres in a train-fold LDA space (beta 0.1)
  transductive ET     ExtraTrees on covariances retrained with the file's pseudo-labelled windows (w 20)
  self-training       src/adapt.self_train: cross-fitted logistic regression on the file's own
                      whitened PCA features (3 person-relative views x 10/20 dims), pseudo-labels from
                      Hungarian, z <- Hungarian(log P + 0.5 log Q), 3 rounds

Checks: robustness grid over the self-training settings; drift diagnostic WITHOUT labels (CV only:
remove a time trend fitted on windows decoded as rest); stress test on files that merge two sessions.
Test: self-training on files of one session's size (<= 60 actions), Hungarian only on larger files.

Run: python -I -u experiments/exp022_self_training.py 2>&1 | tee logs/exp022.log
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from src import adapt
from src.data import CLASSES, ROOT, guided_segments, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF = ROOT / "data/processed/oof"
B_NAMES = ["LGBM covariance", "CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)", "ExtraTrees", "SVM", "kNN", "MLP",
           "ET covariance", "SVM covariance"]
E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)    # all members (B's + aligned CNNs) and exp024's choice
ENSEMBLE = [str(n) for n in E["chosen"]]                       # ensemble C
TAG = "C" if ENSEMBLE != B_NAMES else "B"
ST = dict(w=0.5, iters=3, C=0.2, dims=(10, 20))                # chosen settings (middle of the grid, not its best cell)

# ------------------------------------------------------------------ data, features, ensemble probabilities
tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
seg = guided_segments(tr).set_index("seg_id")
t_win = seg.t0.reindex(m.seg_id).to_numpy() + m.offset.to_numpy()
Xte, mte = make_test_windows(te)
fte = mte.file_id.values
Xm, Xtem = notch_mains_all(X), notch_mains_all(Xte)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
M = reference(C)
Fn, Fn_te = session_normalize_ref(F, s, ref).to_numpy(), session_normalize_ref(Fte, fte + 100).to_numpy()
TG, TG_te = tangent_at(C, M), tangent_at(Cte, M)
TS, TS_te = tangent_features(C, s, ref), tangent_features(Cte, fte)
views = lambda fn, tg, ts: [ts, np.concatenate([fn, ts], 1), np.concatenate([fn, tg, ts], 1)]
V, V_te = [v[ref] for v in views(Fn, TG, TS)], views(Fn_te, TG_te, TS_te)

names = [str(n) for n in E["names"]]
P = {sch: np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in ENSEMBLE], 0) for sch in ("session", "person")}
P_B = {sch: np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in B_NAMES], 0) for sch in ("session", "person")}
P_te = np.mean([E[f"test_{names.index(n)}"] for n in ENSEMBLE], 0)
yr, sr, tr_ = y[ref], s[ref], t_win[ref]
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))
log(f"{ref.sum()} evaluation windows, {len(Xte)} test actions, ensemble {TAG}: {len(ENSEMBLE)} members: {ENSEMBLE}")


def per_file(fn, sch, files=None, probs=None):
    """Apply fn(probabilities, index array) file by file; files: list of index arrays (default: one per session)."""
    files = [np.flatnonzero(sr == g) for g in np.unique(sr)] if files is None else files
    probs = P if probs is None else probs
    yt = np.concatenate([yr[i] for i in files])
    yp = np.concatenate([fn(probs[sch][i], i) for i in files])
    return mf1(yt, yp)


# ------------------------------------------------------------------ 1. methods
hung = lambda p, i: adapt.assign(np.log(np.clip(p, 1e-9, None)))
st = lambda p, i: adapt.self_train(p, [v[i] for v in V], **ST)


def lda_embedding(sch):
    Dall = np.concatenate([Fn, TG, TS], 1)
    Eb = np.zeros((len(y), 5))

    def fit(trn, va):
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=5).fit(Dall[trn], y[trn])
        return va, lda.transform(Dall[va])
    for va, e in Parallel(n_jobs=7)(delayed(fit)(trn, va[ref[va]]) for trn, va in make_folds(s, sch)):
        Eb[va] = e
    return Eb[ref]


def em(p, Eb, beta=0.1, iters=20):
    L = np.log(np.clip(p, 1e-6, None))
    z = adapt.assign(L)
    for _ in range(iters):
        mu = np.stack([Eb[z == c].mean(0) if (z == c).any() else Eb.mean(0) for c in range(6)])
        z_new = adapt.assign(L - 0.5 * beta * ((Eb[:, None] - mu[None]) ** 2).sum(-1))
        if (z_new == z).all():
            break
        z = z_new
    return z


def transductive_et(sch, w=20.0, K=3):
    """ExtraTrees on covariances, retrained with each held-out file's pseudo-labelled windows (cross-fitted)."""
    D = np.concatenate([TG, TS], 1).astype(np.float32)
    refi = np.flatnonzero(ref)
    pseudo = np.zeros(len(y), int)                   # pseudo-labels from the ensemble's decoding, never the truth
    for g in np.unique(sr):
        i = np.flatnonzero(sr == g)
        pseudo[refi[i]] = hung(P[sch][i], i)

    def fit(trn, va, part, k):
        add, pred = va[part != k], va[part == k]
        mdl = ExtraTreesClassifier(500, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=2)
        mdl.fit(np.concatenate([D[trn], D[add]]), np.concatenate([y[trn], pseudo[add]]),
                sample_weight=np.concatenate([np.ones(len(trn)), np.full(len(add), w)]))
        return pred, mdl.predict_proba(D[pred])
    tasks = []
    for trn, va in make_folds(s, sch):
        va = va[ref[va]]
        part = np.random.default_rng(0).permutation(len(va)) % K
        tasks += [(trn, va, part, k) for k in range(K)]
    o = np.zeros((len(y), 6))
    for pred, p in Parallel(n_jobs=16)(delayed(fit)(*t) for t in tasks):
        o[pred] = p
    return o[ref]


def decode_all(Pm):
    z = np.empty(len(Pm), int)
    for g in np.unique(sr):
        i = np.flatnonzero(sr == g)
        z[i] = hung(Pm[i], i)
    return z


rows = {}
for sch in ("session", "person"):
    Eb = lda_embedding(sch)
    T = transductive_et(sch)
    n_mem = len(ENSEMBLE)
    P_trans = (P[sch] * n_mem - E[f"oof_{sch}_{names.index('ET covariance')}"] + T) / n_mem   # swap the ET-cov member
    res = Parallel(n_jobs=6)(delayed(per_file)(fn, sch, None, pr) for fn, pr in
                             ((hung, P_B), (st, P_B), (hung, P), (lambda p, i: em(p, Eb[i]), P), (st, P)))
    rows[("B: Hungarian only (LB 0.888)", sch)] = res[0]
    rows[("B: self-training", sch)] = res[1]
    rows[(f"{TAG}: Hungarian only", sch)] = res[2]
    rows[(f"{TAG}: EM in train-fold LDA space (exp013)", sch)] = res[3]
    rows[(f"{TAG}: transductive ET-cov inside the ensemble", sch)] = mf1(yr, decode_all(P_trans))
    rows[(f"{TAG}: self-training (src/adapt.py)", sch)] = res[4]
    log(f"{sch}: methods done")
R1 = pd.Series(rows).unstack()
R1["mean"] = R1.mean(axis=1)
R1 = R1.loc[[k for k in dict.fromkeys(r for r, _ in rows)]]
print("\n=== per-file adaptation methods (macro-F1, protocol decoding in every row) ===")
print(R1.round(3).to_string())

# ------------------------------------------------------------------ 2. robustness grid for self-training
grid = [dict(w=w, C=c, dims=dm, iters=3, views=vw) for w in (0.3, 0.5, 0.7) for c in (0.05, 0.2)
        for dm in ((10,), (10, 20)) for vw in ("TS", "3 views")]


def grid_cell(g, sch):
    vs = [0] if g["views"] == "TS" else [0, 1, 2]
    fn = lambda p, i: adapt.self_train(p, [V[k][i] for k in vs], w=g["w"], iters=3, C=g["C"], dims=g["dims"])
    return per_file(fn, sch)


res = Parallel(n_jobs=16)(delayed(grid_cell)(g, sch) for g in grid for sch in ("session", "person"))
G = pd.DataFrame(grid)
G["session"], G["person"] = res[0::2], res[1::2]
base = R1.loc[f"{TAG}: Hungarian only"]
G["gain session"], G["gain person"] = G.session - base["session"], G.person - base["person"]
print(f"\n=== self-training robustness over {len(G)} settings (gain over Hungarian only) ===")
print(G[["gain session", "gain person"]].describe().loc[["mean", "min", "25%", "50%", "max"]].round(3).to_string())
G.to_csv(ROOT / "experiments/exp022_grid.csv", index=False)

# ------------------------------------------------------------------ 3. drift diagnostic without labels (CV only)


def detrend(Z, t, is_rest, deg=2):
    tt = (t - t.mean()) / (t.std() + 1e-9)
    Vd = np.vander(tt, deg + 1)
    coef, *_ = np.linalg.lstsq(Vd[is_rest], Z[is_rest], rcond=None)
    return Z - Vd @ coef + Vd[is_rest].mean(0) @ coef


def st_detrended(p, i):
    z0 = hung(p, i)
    embs = [detrend(adapt.file_embedding(v[i], dm), tr_[i], z0 == 0) for v in V for dm in ST["dims"]]
    return adapt.self_train(p, embs=embs, w=ST["w"], iters=ST["iters"], C=ST["C"])


R3 = pd.DataFrame({sch: {"self-training": R1.loc[f"{TAG}: self-training (src/adapt.py)", sch],
                         "self-training, time trend removed (fitted on windows decoded as rest)": per_file(st_detrended, sch)}
                   for sch in ("session", "person")})
print("\n=== drift diagnostic: if the gain came from slow drift, removing the time trend would kill it ===")
print(R3.round(3).to_string())

# ------------------------------------------------------------------ 4. stress test: two sessions in one file


def merged_files(mode, seed=0):
    rng = np.random.default_rng(seed)
    sess = np.unique(sr)
    out = []
    for k, g in enumerate(sess):
        i = np.flatnonzero(sr == g)
        order = i[np.argsort(m.seg_id.values[ref][i])]
        keep = {"end": order[:-10], "start": order[10:], "random": np.sort(rng.choice(order, len(order) - 10, replace=False))}[mode]
        out.append(np.concatenate([np.flatnonzero(sr == sess[(k + 7) % len(sess)]), keep]))
    return out


R4 = {}
for mode in ("end", "start", "random"):
    for sch in ("session", "person"):
        Fm = merged_files(mode)
        R4[(f"merged (+ session truncated at {mode})", sch, "Hungarian only")] = per_file(hung, sch, Fm)
        R4[(f"merged (+ session truncated at {mode})", sch, "self-training")] = per_file(st, sch, Fm)
R4 = pd.Series(R4).unstack([1, 2])
print("\n=== stress test: a file holding two sessions (self-training assumes ONE person per file) ===")
print(R4.round(3).to_string())

# ------------------------------------------------------------------ 5. test set
z_h = np.empty(len(Xte), int)
z_s = np.empty(len(Xte), int)
for g in np.unique(fte):
    i = np.flatnonzero(fte == g)
    z_h[i] = hung(P_te[i], i)
    z_s[i] = adapt.self_train(P_te[i], [v[i] for v in V_te], **ST) if len(i) <= 60 else z_h[i]
    log(f"test file {g}: {len(i)} actions, {'self-trained' if len(i) <= 60 else 'Hungarian only (more than one session)'}, "
        f"{(z_s[i] != z_h[i]).sum()} changed")
subB = pd.read_csv(ROOT / "submissions/exp018_ensemble_B.csv")
assert (subB.action_id.values == mte.action_id.values).all()
own = ROOT / ("submissions/exp018_ensemble_B.csv" if TAG == "B" else "submissions/exp024_ensemble_C.csv")
log(f"Hungarian-only decoding reproduces {own.name}: {(np.array(CLASSES)[z_h] == pd.read_csv(own).gesture.values).all()}")
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[z_s]})
out = ROOT / f"submissions/exp022_{TAG}_selftrain.csv"
sub.to_csv(out, index=False)
log(f"saved {out.name}: {(z_s != z_h).sum()} of {len(z_s)} actions differ from {TAG} with Hungarian only, "
    f"{(sub.gesture.values != subB.gesture.values).sum()} differ from submission B (LB 0.888)")
print(pd.crosstab(fte, sub.gesture).reindex(columns=CLASSES, fill_value=0).to_string())
pd.concat({"methods": R1, "drift": R3}, axis=0).to_csv(ROOT / "experiments/exp022_self_training.csv")
R4.to_csv(ROOT / "experiments/exp022_stress.csv")
