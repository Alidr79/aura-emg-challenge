"""exp014: model zoo on the notched features. Which learners ADD to the current ensemble?

Same 446 features as the covariance LightGBM (session z-scored hand-crafted + global and
re-centred multi-band tangent features, all after the mains notch). Same folds. Each model is
scored alone and as a third member blended into the nb07 ensemble (covariance LightGBM +
pretrained CNN), with the blend weight chosen on the mean of four CV scores.

Run: python -I -u experiments/exp014_model_zoo.py 2>&1 | tee logs/exp014.log
"""
import math
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.cv import LGB_PARAMS, balanced_weights
from src.data import ROOT, load, make_train_windows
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
Xm = notch_mains_all(X)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
D = pd.concat([session_normalize_ref(F, s, ref).add_prefix("m_"), tangent_frame(tangent_at(C, reference(C)), "m_rg_"),
               tangent_frame(tangent_features(C, s, ref), "m_rt_")], axis=1).to_numpy(np.float32)
W = balanced_weights(y)
log(f"features {D.shape}")

pca_std = lambda k: [StandardScaler(), PCA(k, whiten=True, random_state=0)]
ZOO = {
    "LDA (shrinkage)": lambda: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")),
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)),
    "kNN k=25 (PCA 64)": lambda: make_pipeline(*pca_std(64), KNeighborsClassifier(25, weights="distance")),
    "kNN k=75 (PCA 32)": lambda: make_pipeline(*pca_std(32), KNeighborsClassifier(75, weights="distance")),
    "SVM rbf (PCA 64)": lambda: make_pipeline(*pca_std(64), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    "ExtraTrees": lambda: ExtraTreesClassifier(600, max_features="sqrt", min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=0),
    "MLP (256)": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, max_iter=200, early_stopping=True, random_state=0)),
    "LGBM regularised": lambda: lgb.LGBMClassifier(**{**LGB_PARAMS, "n_estimators": 400, "learning_rate": 0.03, "num_leaves": 15,
                                                      "min_child_samples": 80, "colsample_bytree": 0.5, "reg_lambda": 5.0}, n_jobs=2),
}


def fit_predict(name, Dm, ym, Wm, trn, va):      # arrays passed as arguments -> memory-mapped, not copied
    mdl = ZOO[name]()
    if name == "LGBM regularised":
        mdl.fit(Dm[trn], ym[trn], sample_weight=Wm[trn])
    else:
        mdl.fit(Dm[trn], ym[trn])
    return va, mdl.predict_proba(Dm[va])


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
PC = np.load(ROOT / "data/processed/oof/cnn_pretrained_best.npz")
LG = np.load(ROOT / "data/processed/oof/lgbm_riemann_notched.npz")
BASE = {sch: 0.4 * PC[f"oof_{sch}"] + 0.6 * LG[f"oof_{sch}"] for sch in ("session", "person")}


def scores(P):
    out = []
    for sch in ("session", "person"):
        p = P[sch][ref]
        out += [mf1(y[ref], p.argmax(1)), mf1(y[ref], hungarian(p, s[ref]))]
    return out


base_sc = scores(BASE)
log("nb07 ensemble: session %.3f / %.3f | person %.3f / %.3f (argmax / Hungarian)" % tuple(base_sc))
OOF, rows = {}, []
for name in ZOO:
    t = time.time()
    OOF[name] = {}
    for sch in ("session", "person"):
        folds = [(trn, va[ref[va]]) for trn, va in make_folds(s, sch)]
        o = np.zeros((len(y), 6))
        for va, p in Parallel(n_jobs=7)(delayed(fit_predict)(name, D, y, W, trn, va) for trn, va in folds):
            o[va] = p
        OOF[name][sch] = o
    alone = scores(OOF[name])
    best = (0.0, base_sc)
    for w in (0.1, 0.2, 0.3, 0.4, 0.5):
        sc = scores({sch: (1 - w) * BASE[sch] + w * OOF[name][sch] for sch in ("session", "person")})
        if np.mean(sc) > np.mean(best[1]):
            best = (w, sc)
    rows.append({"model": name, "alone sess argmax": alone[0], "alone sess Hung": alone[1], "alone pers argmax": alone[2],
                 "alone pers Hung": alone[3], "added w": best[0], "ens sess argmax": best[1][0], "ens sess Hung": best[1][1],
                 "ens pers argmax": best[1][2], "ens pers Hung": best[1][3], "ens mean gain": np.mean(best[1]) - np.mean(base_sc)})
    log(f"{name:22s} alone {alone[0]:.3f}/{alone[1]:.3f} | {alone[2]:.3f}/{alone[3]:.3f}   + to ensemble (w {best[0]}): "
        f"{best[1][0]:.3f}/{best[1][1]:.3f} | {best[1][2]:.3f}/{best[1][3]:.3f}   mean gain {np.mean(best[1]) - np.mean(base_sc):+.3f}   ({time.time() - t:.0f} s)")
    np.savez(ROOT / f"data/processed/oof/zoo_{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')}.npz",
             oof_session=OOF[name]["session"], oof_person=OOF[name]["person"], ref=ref, y=y, s=s, name=name)

R = pd.DataFrame(rows).set_index("model")
print("\n=== model zoo (session / person; argmax / Hungarian) ===")
print(R.round(3).to_string())
R.to_csv(ROOT / "experiments/exp014_model_zoo.csv")
