"""exp017: multi-family ensemble (covariance LightGBM, pretrained CNNs, ExtraTrees, SVM, kNN, MLP).

Weights are compared three ways on the out-of-fold predictions of both CV schemes:
  equal          every member the same weight
  log-loss       weights minimising the average multi-class log-loss (smooth, principled)
  F1 search      random Dirichlet search maximising the mean of four F1 scores
                 (optimistic: it is tuned on the very scores it reports)
The chosen weighting is then applied to test predictions: every zoo member is refitted on
all 28 sessions, then Hungarian protocol decoding is applied per test file.

Run: python -I -u experiments/exp017_big_ensemble.py 2>&1 | tee logs/exp017.log
"""
import math
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.metrics import f1_score

from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features, tangent_frame
from src.zoo import MODELS

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF_DIR = ROOT / "data/processed/oof"

FILES = {"LGBM covariance": "lgbm_riemann_notched", "CNN frozen (3 seeds)": "cnn_frozen_3seeds",
         "CNN LP-FT (3 seeds)": "cnn_lpft_3seeds", "ExtraTrees": "zoo_best_et", "SVM": "zoo_best_svm",
         "kNN": "zoo_best_knn", "MLP": "zoo_best_mlp"}
O = {n: dict(np.load(OOF_DIR / f"{f}.npz", allow_pickle=True)) for n, f in FILES.items()}
names = list(O)
ref, y, s = O["LGBM covariance"]["ref"], O["LGBM covariance"]["y"], O["LGBM covariance"]["s"]
for n in names:
    assert (O[n]["ref"] == ref).all() and (O[n]["y"] == y).all()
yr, sr = y[ref], s[ref]


def hungarian(p, groups):
    out = p.argmax(1).copy()
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        n = len(i)
        k = math.ceil(n / 10)
        sl = np.repeat(np.arange(6), [n - 5 * k] + [k] * 5)
        r, c = linear_sum_assignment(-np.log(np.clip(p[i], 1e-9, None))[:, sl])
        out[i[r]] = sl[c]
    return out


mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))
P = {sch: np.stack([O[n][f"oof_{sch}"][ref] for n in names]) for sch in ("session", "person")}   # (K, N, 6)


def scores(w):
    out = []
    for sch in ("session", "person"):
        p = np.tensordot(w, P[sch], 1)
        out += [mf1(yr, p.argmax(1)), mf1(yr, hungarian(p, sr))]
    return np.array(out)


def logloss(theta):
    w = np.exp(theta - theta.max())
    w /= w.sum()
    return np.mean([-np.log(np.clip(np.tensordot(w, P[sch], 1)[np.arange(len(yr)), yr], 1e-9, None)).mean()
                    for sch in ("session", "person")])


rows = {}
for n_i, n in enumerate(names):
    w = np.eye(len(names))[n_i]
    rows[f"alone: {n}"] = scores(w)
w_eq = np.ones(len(names)) / len(names)
rows["ENSEMBLE equal weights"] = scores(w_eq)
th = minimize(logloss, np.zeros(len(names)), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6}).x
w_ll = np.exp(th - th.max()); w_ll /= w_ll.sum()
rows["ENSEMBLE log-loss weights"] = scores(w_ll)
rng = np.random.default_rng(0)
best_w, best = None, -1
for _ in range(1500):
    w = rng.dirichlet(np.ones(len(names)))
    sc = scores(w).mean()
    if sc > best:
        best, best_w = sc, w
rows["ENSEMBLE F1-search weights (optimistic)"] = scores(best_w)
rows["nb07 (LGBM 0.6 + CNN frozen 0.4)"] = scores(np.array([0.6, 0.4, 0, 0, 0, 0, 0]))
R = pd.DataFrame(rows, index=["sess argmax", "sess Hung", "pers argmax", "pers Hung"]).T
R["mean"] = R.mean(axis=1)
print(R.round(3).to_string())
print("\nweights:")
print(pd.DataFrame({"equal": w_eq, "log-loss": w_ll, "F1 search": best_w}, index=names).round(3).to_string())
R.to_csv(ROOT / "experiments/exp017_big_ensemble.csv")

# ------------------------------------------------------------------ test predictions
choice = "log-loss" if R.loc["ENSEMBLE log-loss weights", "mean"] >= R.loc["ENSEMBLE equal weights", "mean"] else "equal"
W = w_ll if choice == "log-loss" else w_eq
log(f"test submission uses {choice} weights")
tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
s_all = m.file_id.values
ref_all = np.zeros(len(m), bool)
ref_all[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
assert (ref_all == ref).all()
Xte, mte = make_test_windows(te)
fte = mte.file_id.values
Xm, Xtem = notch_mains_all(X), notch_mains_all(Xte)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
M = reference(C)
D = pd.concat([session_normalize_ref(F, s_all, ref).add_prefix("m_"), tangent_frame(tangent_at(C, M), "m_rg_"),
               tangent_frame(tangent_features(C, s_all, ref), "m_rt_")], axis=1)
D_te = pd.concat([session_normalize_ref(Fte, fte + 100).add_prefix("m_"), tangent_frame(tangent_at(Cte, M), "m_rg_"),
                  tangent_frame(tangent_features(Cte, fte), "m_rt_")], axis=1)[D.columns]
D, D_te = D.to_numpy(np.float32), D_te.to_numpy(np.float32)


def fit_test(name):
    cfg = str(O[name]["config"])
    mdl = MODELS[cfg]()
    mdl.fit(D, y)
    return name, mdl.predict_proba(D_te)


for name, p in Parallel(n_jobs=4)(delayed(fit_test)(n) for n in ("ExtraTrees", "SVM", "kNN", "MLP")):
    O[name]["test"] = p
    log(f"{name} ({O[name]['config']}) refitted on all sessions")
p_te = sum(w * O[n]["test"] for w, n in zip(W, names))
pred = hungarian(p_te, fte)
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[pred]})
sub.to_csv(ROOT / "submissions/exp017_big_ensemble.csv", index=False)
np.savez(OOF_DIR / "ensemble_exp017.npz", test=p_te, weights=W, names=np.array(names),
         **{f"test_{i}": O[n]["test"] for i, n in enumerate(names)})
s7 = pd.read_csv(ROOT / "submissions/nb07_pretrained_ens_protocol.csv").gesture.values
log(f"agreement with nb07 (LB 0.783): {(sub.gesture.values == s7).mean():.0%} | per file: "
    + " ".join(f"{(sub.gesture.values[fte == g] == s7[fte == g]).mean():.0%}" for g in np.unique(fte)))
print("argmax counts per test file before decoding:")
print(pd.crosstab(fte, np.array(CLASSES)[p_te.argmax(1)]).reindex(columns=CLASSES, fill_value=0).to_string())
