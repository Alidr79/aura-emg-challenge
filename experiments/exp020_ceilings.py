"""exp020: where is the remaining headroom? Three ceilings for ensemble B (session CV / person CV).

1. Error anatomy: B's confusions; rest windows broken down by the protocol block they sit in;
   optical pinch value (camera hand tracking, train only) of pinch windows B gets right vs wrong.
2. Hand-tracking ceiling: a classifier that sees the TRUE optical kinematics of each window
   (finger curls, pinch, openness, thumb-up; never available at test time).
3. Calibration ceiling: a model trained on the SAME session's labelled windows (leave one segment
   out, optionally also dropping +-2 neighbouring segments against slow drift), alone and blended
   with B. This bounds what any unsupervised per-person adaptation could reach.

Run: python -I -u experiments/exp020_ceilings.py 2>&1 | tee logs/exp020.log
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from src.adapt import assign
from src.data import CLASSES, ROOT, guided_segments, load, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, tangent_features

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF = ROOT / "data/processed/oof"
B_NAMES = ["LGBM covariance", "CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)", "ExtraTrees", "SVM", "kNN", "MLP",
           "ET covariance", "SVM covariance"]
KIN = ["thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up"]

tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s, sg = m.y.values, m.file_id.values, m.seg_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
yr, sr = y[ref], s[ref]
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))


def hungarian(p, groups):
    out = np.empty(len(p), int)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        out[i] = assign(np.log(np.clip(p[i], 1e-9, None)))
    return out


def score4(ps, pp):
    return [mf1(yr, ps.argmax(1)), mf1(yr, hungarian(ps, sr)), mf1(yr, pp.argmax(1)), mf1(yr, hungarian(pp, sr))]


E = np.load(OOF / "ensemble_exp018.npz", allow_pickle=True)
names = [str(n) for n in E["names"]]
B = {sch: np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in B_NAMES], 0) for sch in ("session", "person")}
COLS = ["sess argmax", "sess Hung", "pers argmax", "pers Hung"]

# ------------------------------------------------------------------ per-window optical kinematics (train only)
seg = guided_segments(tr).set_index("seg_id")
t, fid, Kraw = tr.t.to_numpy(), tr.file_id.to_numpy(), tr[KIN].to_numpy(np.float64)
start = {f: np.flatnonzero(fid == f)[0] for f in np.unique(fid)}
tf = {f: t[fid == f] for f in np.unique(fid)}
K = np.zeros((len(m), len(KIN)))
for j, (f, si, off) in enumerate(zip(m.file_id.values, sg, m.offset.values)):
    a0 = seg.t0[si] + off
    a = start[f] + np.searchsorted(tf[f], a0, "left")
    b = start[f] + np.searchsorted(tf[f], a0 + 1.4, "right")
    K[j] = np.nanmean(Kraw[a:b], 0)
K = np.where(np.isnan(K), np.nanmean(K, 0), K)
log("optical kinematics per window ready")

# ------------------------------------------------------------------ 1. error anatomy
block = seg.label.where(seg.label != "rest").groupby(seg.file_id).transform(lambda b: b.bfill().ffill())
R1 = pd.DataFrame({"label": np.array(CLASSES)[yr], "block": block.reindex(sg[ref]).values,
                   "optical_pinch": K[ref, KIN.index("pinch")]})
for sch in ("session", "person"):
    R1[f"pred_{sch}"] = np.array(CLASSES)[hungarian(B[sch], sr)]
    print(f"\n=== B ({sch} CV, Hungarian): confusion (rows = truth) ===")
    print(pd.crosstab(R1.label, R1[f"pred_{sch}"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_string())
    rr = R1[R1.label == "rest"]
    print(f"rest windows by block -> prediction ({sch} CV):")
    print(pd.crosstab(rr.block, rr[f"pred_{sch}"]).reindex(columns=CLASSES, fill_value=0).to_string())
    pp = R1[R1.label == "pinch"]
    ok_p = pp[f"pred_{sch}"] == "pinch"
    print(f"optical pinch of pinch windows: predicted right {pp.optical_pinch[ok_p].mean():.2f} | wrong {pp.optical_pinch[~ok_p].mean():.2f}")

# ------------------------------------------------------------------ 2. hand-tracking ceiling
rows = {"ensemble B": score4(B["session"], B["person"])}


def fit_kin(trn, va):
    mdl = ExtraTreesClassifier(500, max_features=0.5, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=0)
    return va, mdl.fit(K[trn], y[trn]).predict_proba(K[va])


P = {}
for sch in ("session", "person"):
    o = np.zeros((len(y), 6))
    for va, p in Parallel(n_jobs=7)(delayed(fit_kin)(trn, va[ref[va]]) for trn, va in make_folds(s, sch)):
        o[va] = p
    P[sch] = o[ref]
rows["TRUE hand kinematics (8 values) -> ExtraTrees"] = score4(P["session"], P["person"])
log("hand-tracking ceiling done")

# ------------------------------------------------------------------ 3. calibration ceiling (same-session labels)
Xm = notch_mains_all(X)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
D = np.concatenate([session_normalize_ref(F, s, ref).to_numpy(), tangent_features(C, s, ref)], 1)


def one_session(g, gap, kind):
    i = np.flatnonzero(s == g)
    segs = np.unique(sg[i])
    out = []
    for k, hs in enumerate(segs):
        trn = i[~np.isin(sg[i], segs[max(0, k - gap): k + gap + 1])]
        te = i[(sg[i] == hs) & ref[i]]
        if kind == "LDA":
            mdl = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        else:
            mdl = ExtraTreesClassifier(200, max_features=0.1, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=0)
        mdl.fit(D[trn], y[trn])
        p = np.zeros((len(te), 6))
        p[:, mdl.classes_] = mdl.predict_proba(D[te])
        out.append((te, p))
    return out


for kind in ("LDA", "ExtraTrees"):
    for gap in (0, 2):
        Pw = np.zeros((len(y), 6))
        for out in Parallel(n_jobs=14)(delayed(one_session)(g, gap, kind) for g in np.unique(s)):
            for te, p in out:
                Pw[te] = p
        O = Pw[ref]
        tag = f"same-session {kind}, drop +-{gap} neighbours"
        rows[f"{tag}: alone"] = score4(O, O)
        rows[f"{tag}: blended with B (w 0.3)"] = score4(0.7 * B["session"] + 0.3 * O, 0.7 * B["person"] + 0.3 * O)
        log(f"{tag} done")
R = pd.DataFrame(rows, index=COLS).T
R["mean"] = R.mean(axis=1)
print("\n=== ceilings (the 'same-session' rows use that session's TRUE labels: an upper bound, not a method) ===")
print(R.round(3).to_string())
R.to_csv(ROOT / "experiments/exp020_ceilings.csv")
