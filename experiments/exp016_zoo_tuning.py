"""exp016: quick tuning of the zoo members that added to the ensemble (exp014).

ExtraTrees, RBF-SVM, kNN and MLP on the same 446 notched features and folds.
Each config: session + person CV, scored alone and as an added member of the nb07 ensemble.
Best OOFs saved as data/processed/oof/zoo_best_<model>.npz.

Run: python -I -u experiments/exp016_zoo_tuning.py 2>&1 | tee logs/exp016.log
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
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

pca_std = lambda k: [StandardScaler(), PCA(k, whiten=True, random_state=0)]
CONFIGS = {
    "et": {
        "ET sqrt leaf3": lambda: ExtraTreesClassifier(1000, max_features="sqrt", min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=0),
        "ET sqrt leaf1": lambda: ExtraTreesClassifier(1000, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", n_jobs=2, random_state=0),
        "ET sqrt leaf10": lambda: ExtraTreesClassifier(1000, max_features="sqrt", min_samples_leaf=10, class_weight="balanced", n_jobs=2, random_state=0),
        "ET 0.1 leaf3": lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=0),
        "ET log2 leaf3": lambda: ExtraTreesClassifier(1000, max_features="log2", min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=0),
        "ET sqrt leaf3 bal-sub": lambda: ExtraTreesClassifier(1000, max_features="sqrt", min_samples_leaf=3, class_weight="balanced_subsample", bootstrap=True, max_samples=0.5, n_jobs=2, random_state=0),
    },
    "svm": {
        "SVM C1 pca64": lambda: make_pipeline(*pca_std(64), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
        "SVM C0.5 pca64": lambda: make_pipeline(*pca_std(64), SVC(C=0.5, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
        "SVM C3 pca64": lambda: make_pipeline(*pca_std(64), SVC(C=3.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
        "SVM C1 pca32": lambda: make_pipeline(*pca_std(32), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
        "SVM C1 pca128": lambda: make_pipeline(*pca_std(128), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0)),
    },
    "knn": {
        "kNN k75 pca32": lambda: make_pipeline(*pca_std(32), KNeighborsClassifier(75, weights="distance")),
        "kNN k150 pca32": lambda: make_pipeline(*pca_std(32), KNeighborsClassifier(150, weights="distance")),
        "kNN k75 pca16": lambda: make_pipeline(*pca_std(16), KNeighborsClassifier(75, weights="distance")),
        "kNN k150 pca16": lambda: make_pipeline(*pca_std(16), KNeighborsClassifier(150, weights="distance")),
        "kNN k300 pca16": lambda: make_pipeline(*pca_std(16), KNeighborsClassifier(300, weights="distance")),
    },
    "mlp": {
        "MLP 256 a1e-2": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, max_iter=200, early_stopping=True, random_state=0)),
        "MLP 256 a1e-1": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-1, max_iter=200, early_stopping=True, random_state=0)),
        "MLP 512-128 a1e-1": lambda: make_pipeline(StandardScaler(), MLPClassifier((512, 128), alpha=1e-1, max_iter=200, early_stopping=True, random_state=0)),
        "MLP 256 a1 ": lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1.0, max_iter=300, early_stopping=True, random_state=0)),
    },
}
FLAT = {name: f for fam in CONFIGS.values() for name, f in fam.items()}


def fit_predict(name, Dm, ym, trn, va):
    mdl = FLAT[name]()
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


base_mean = np.mean(scores(BASE))
FOLDS = {sch: [(trn, va[ref[va]]) for trn, va in make_folds(s, sch)] for sch in ("session", "person")}
rows, OOF = [], {}
for fam, cfgs in CONFIGS.items():
    for name in cfgs:
        t = time.time()
        OOF[name] = {}
        for sch in ("session", "person"):
            o = np.zeros((len(y), 6))
            for va, p in Parallel(n_jobs=7)(delayed(fit_predict)(name, D, y, trn, va) for trn, va in FOLDS[sch]):
                o[va] = p
            OOF[name][sch] = o
        alone = scores(OOF[name])
        gain = max(np.mean(scores({sch: (1 - w) * BASE[sch] + w * OOF[name][sch] for sch in BASE})) - base_mean
                   for w in (0.1, 0.2, 0.3, 0.4, 0.5))
        rows.append({"family": fam, "config": name, "sess argmax": alone[0], "sess Hung": alone[1], "pers argmax": alone[2],
                     "pers Hung": alone[3], "alone mean": np.mean(alone), "ensemble gain": gain})
        log(f"{name:24s} alone {alone[0]:.3f}/{alone[1]:.3f} | {alone[2]:.3f}/{alone[3]:.3f} (mean {np.mean(alone):.3f}) "
            f"| ensemble gain {gain:+.3f} ({time.time() - t:.0f} s)")
R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments/exp016_zoo_tuning.csv", index=False)
print("\n=== best config per family (by alone mean) ===")
best = R.sort_values("alone mean", ascending=False).groupby("family").head(1)
print(best.round(3).to_string(index=False))
for _, b in best.iterrows():
    np.savez(ROOT / f"data/processed/oof/zoo_best_{b.family}.npz", oof_session=OOF[b.config]["session"],
             oof_person=OOF[b.config]["person"], ref=ref, y=y, s=s, config=b.config)
log("saved zoo_best_<family>.npz")
