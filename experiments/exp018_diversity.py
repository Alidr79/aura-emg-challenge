"""exp018: more diversity for the ensemble — same learners on different feature VIEWS, extra seeds —
then Caruana greedy ensemble selection (with replacement) vs plain equal weights.

Views of the 446 notched features:
  all        Fn + TG + TS                       (as in exp014-017)
  relative   Fn + TS   (person-relative only: z-scored + re-centred)
  covariance TG + TS   (multi-band covariance only)
  handcraft  Fn        (158 hand-crafted only)
Caruana selection is run on the session CV and checked on the person CV (and vice versa)
to see whether it generalises or just fits the CV it was tuned on.

Run: python -I -u experiments/exp018_diversity.py 2>&1 | tee logs/exp018.log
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

from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features, tangent_frame

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF_DIR = ROOT / "data/processed/oof"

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
Xm, Xtem = notch_mains_all(X), notch_mains_all(Xte)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
M = reference(C)
TR = {"Fn": session_normalize_ref(F, s, ref).add_prefix("m_"), "TG": tangent_frame(tangent_at(C, M), "m_rg_"),
      "TS": tangent_frame(tangent_features(C, s, ref), "m_rt_")}
TE = {"Fn": session_normalize_ref(Fte, fte + 100).add_prefix("m_"), "TG": tangent_frame(tangent_at(Cte, M), "m_rg_"),
      "TS": tangent_frame(tangent_features(Cte, fte), "m_rt_")}
VIEWS = {"all": ["Fn", "TG", "TS"], "relative": ["Fn", "TS"], "covariance": ["TG", "TS"], "handcraft": ["Fn"]}
DV = {v: pd.concat([TR[b] for b in bl], axis=1).to_numpy(np.float32) for v, bl in VIEWS.items()}
DV_te = {v: pd.concat([TE[b] for b in bl], axis=1).to_numpy(np.float32) for v, bl in VIEWS.items()}

pca_std = lambda k: [StandardScaler(), PCA(k, whiten=True, random_state=0)]
NEW = {   # name: (view, factory)
    "ET relative": ("relative", lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=1)),
    "ET covariance": ("covariance", lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=2)),
    "ET handcraft": ("handcraft", lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=3)),
    "ET all seed2": ("all", lambda: ExtraTreesClassifier(1000, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", n_jobs=2, random_state=4)),
    "MLP relative": ("relative", lambda: make_pipeline(StandardScaler(), MLPClassifier((512, 128), alpha=1e-1, max_iter=200, early_stopping=True, random_state=1))),
    "MLP covariance": ("covariance", lambda: make_pipeline(StandardScaler(), MLPClassifier((512, 128), alpha=1e-1, max_iter=200, early_stopping=True, random_state=2))),
    "MLP all seed2": ("all", lambda: make_pipeline(StandardScaler(), MLPClassifier((512, 128), alpha=1e-1, max_iter=200, early_stopping=True, random_state=3))),
    "SVM relative": ("relative", lambda: make_pipeline(*pca_std(32), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0))),
    "SVM covariance": ("covariance", lambda: make_pipeline(*pca_std(32), SVC(C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=0))),
    "kNN relative": ("relative", lambda: make_pipeline(*pca_std(32), KNeighborsClassifier(75, weights="distance"))),
}


def fit_predict(name, Dm, ym, trn, va):
    mdl = NEW[name][1]()
    mdl.fit(Dm[trn], ym[trn])
    return va, mdl.predict_proba(Dm[va])


def fit_test(name):
    v = NEW[name][0]
    mdl = NEW[name][1]()
    mdl.fit(DV[v], y)
    return name, mdl.predict_proba(DV_te[v])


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
yr, sr = y[ref], s[ref]
FOLDS = {sch: [(trn, va[ref[va]]) for trn, va in make_folds(s, sch)] for sch in ("session", "person")}

# existing members (exp017) + new ones
E17 = np.load(OOF_DIR / "ensemble_exp017.npz", allow_pickle=True)
OLD = {"LGBM covariance": "lgbm_riemann_notched", "CNN frozen (3 seeds)": "cnn_frozen_3seeds", "CNN LP-FT (3 seeds)": "cnn_lpft_3seeds",
       "ExtraTrees": "zoo_best_et", "SVM": "zoo_best_svm", "kNN": "zoo_best_knn", "MLP": "zoo_best_mlp"}
OOF = {n: {sch: np.load(OOF_DIR / f"{f}.npz")[f"oof_{sch}"][ref] for sch in ("session", "person")} for n, f in OLD.items()}
TEST = {str(n): E17[f"test_{i}"] for i, n in enumerate(E17["names"])}
for name, (view, _) in NEW.items():
    t = time.time()
    OOF[name] = {}
    for sch in ("session", "person"):
        o = np.zeros((len(y), 6))
        for va, p in Parallel(n_jobs=7)(delayed(fit_predict)(name, DV[view], y, trn, va) for trn, va in FOLDS[sch]):
            o[va] = p
        OOF[name][sch] = o[ref]
    log(f"{name:16s} session {mf1(yr, OOF[name]['session'].argmax(1)):.3f} / {mf1(yr, hungarian(OOF[name]['session'], sr)):.3f} | "
        f"person {mf1(yr, OOF[name]['person'].argmax(1)):.3f} / {mf1(yr, hungarian(OOF[name]['person'], sr)):.3f} ({time.time() - t:.0f} s)")
names = list(OOF)


def score(members, sch):
    p = np.mean([OOF[n][sch] for n in members], 0)
    return np.array([mf1(yr, p.argmax(1)), mf1(yr, hungarian(p, sr))])


def caruana(sch, steps=25):
    """Greedy forward selection with replacement on one CV scheme's mean(argmax, Hungarian) F1."""
    chosen = []
    for _ in range(steps):
        best = max(names, key=lambda n: score(chosen + [n], sch).mean())
        chosen.append(best)
    return chosen


rows = {}
rows["exp017: 7 members, equal"] = np.r_[score(list(OLD), "session"), score(list(OLD), "person")]
rows[f"all {len(names)} members, equal"] = np.r_[score(names, "session"), score(names, "person")]
sel_s, sel_p = caruana("session"), caruana("person")
rows["Caruana tuned on SESSION"] = np.r_[score(sel_s, "session"), score(sel_s, "person")]
rows["Caruana tuned on PERSON"] = np.r_[score(sel_p, "session"), score(sel_p, "person")]
R = pd.DataFrame(rows, index=["sess argmax", "sess Hung", "pers argmax", "pers Hung"]).T
R["mean"] = R.mean(axis=1)
print("\n=== ensembles (Caruana rows are optimistic on the scheme they were tuned on) ===")
print(R.round(3).to_string())
print("\nCaruana(session) picks:", pd.Series(sel_s).value_counts().to_dict())
print("Caruana(person)  picks:", pd.Series(sel_p).value_counts().to_dict())
R.to_csv(ROOT / "experiments/exp018_diversity.csv")

# test predictions for the all-members equal ensemble
for name, p in Parallel(n_jobs=5)(delayed(fit_test)(n) for n in NEW):
    TEST[name] = p
p_te = np.mean([TEST[n] for n in names], 0)
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[hungarian(p_te, fte)]})
sub.to_csv(ROOT / "submissions/exp018_diverse_ensemble.csv", index=False)
np.savez(OOF_DIR / "ensemble_exp018.npz", names=np.array(names), test=p_te,
         **{f"test_{i}": TEST[n] for i, n in enumerate(names)},
         **{f"oof_session_{i}": OOF[n]["session"] for i, n in enumerate(names)},
         **{f"oof_person_{i}": OOF[n]["person"] for i, n in enumerate(names)})
s17 = pd.read_csv(ROOT / "submissions/exp017_big_ensemble.csv").gesture.values
log(f"saved exp018_diverse_ensemble.csv | agreement with exp017: {(sub.gesture.values == s17).mean():.0%}")
