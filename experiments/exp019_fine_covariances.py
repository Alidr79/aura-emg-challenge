"""exp019: richer covariance features for the strongest single model (ExtraTrees on covariances).

Covariance tangent features carry most of the information (exp018: ExtraTrees on TG+TS alone
was the best single model). Two richer variants, both after the mains notch:
  fine bands   8 narrow bands (20-122 Hz) instead of 4 broad ones
  lagged       full band, each channel stacked with itself delayed by 3 samples (12 ms):
               a 16x16 covariance that also captures cross-channel TIMING (phase), which a
               plain covariance discards
Each gives a global view (fixed train reference) and a per-session re-centred view, like nb05.

Run: python -I -u experiments/exp019_fine_covariances.py 2>&1 | tee logs/exp019.log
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
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.folds import make_folds
from src.preprocess import FS, filter_emg, notch_mains_all
from src.riemann import cached_covariances, invsqrtm, logm, reference

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF_DIR = ROOT / "data/processed/oof"
FINE = [(20, 30), (30, 42), (42, 55), (55, 68), (68, 82), (82, 96), (96, 110), (110, 122)]
SOS = [butter(4, b, "bandpass", fs=FS, output="sos") for b in FINE]
LAG = 3


def shrink(Cm):
    return Cm + 1e-3 * np.trace(Cm) / len(Cm) * np.eye(len(Cm))


def window_feats(x):
    e = x[:, :8] - x[:, :8].mean(0)
    fine = []
    for sos in SOS:
        z = sosfiltfilt(sos, e, axis=0, padlen=min(27, len(e) - 1))
        fine.append(shrink(z.T @ z / len(z)))
    f = filter_emg(e)
    a = np.concatenate([f[LAG:], f[:-LAG]], 1)                  # [x(t), x(t-lag)] -> 16 channels
    return np.stack(fine), shrink(a.T @ a / len(a))


def all_feats(X):
    parts = Parallel(n_jobs=-1)(delayed(lambda xs: [window_feats(x) for x in xs])([X[i] for i in c])
                                for c in np.array_split(np.arange(len(X)), 72) if len(c))
    flat = [r for p in parts for r in p]
    return np.stack([r[0] for r in flat]), np.stack([r[1] for r in flat])[:, None]       # (N, 8, 8, 8), (N, 1, 16, 16)


def tangent(covs, Mref):
    n = covs.shape[-1]
    iu = np.triu_indices(n)
    w = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    P = invsqrtm(Mref)
    return (logm(P[None] @ covs @ P[None])[..., iu[0], iu[1]] * w).reshape(len(covs), -1)


def views(covs, groups, ref_mask, M_global):
    """global view (fixed reference) + per-group re-centred view."""
    g = tangent(covs, M_global)
    r = np.empty_like(g)
    for k in np.unique(groups):
        i = groups == k
        r[i] = tangent(covs[i], reference(covs, i & ref_mask))
    return np.concatenate([g, r], 1)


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
Cf, Cl = all_feats(Xm)
Cf_te, Cl_te = all_feats(Xtem)
log(f"fine-band covariances {Cf.shape}, lagged {Cl.shape}")
C4, C4_te = cached_covariances(Xm, "train_ok_s01_mains"), cached_covariances(Xtem, "test_mains")
ones_te = np.ones(len(Xte), bool)
SETS = {}
for name, (Ctr, Cte) in {"4 bands (exp018)": (C4, C4_te), "8 fine bands": (Cf, Cf_te), "lagged 16x16": (Cl, Cl_te)}.items():
    Mg = reference(Ctr)
    SETS[name] = (views(Ctr, s, ref, Mg).astype(np.float32), views(Cte, fte, ones_te, Mg).astype(np.float32))
SETS["8 fine + lagged"] = tuple(np.concatenate([SETS["8 fine bands"][k], SETS["lagged 16x16"][k]], 1) for k in (0, 1))
SETS["4 + 8 fine + lagged"] = tuple(np.concatenate([SETS["4 bands (exp018)"][k], SETS["8 fine bands"][k], SETS["lagged 16x16"][k]], 1)
                                   for k in (0, 1))
log("feature sets: " + ", ".join(f"{k} {v[0].shape[1]}" for k, v in SETS.items()))

ET = lambda: ExtraTreesClassifier(1000, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=2)


def fit_predict(Dm, ym, trn, va):
    mdl = ET()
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
yr, sr = y[ref], s[ref]
FOLDS = {sch: [(trn, va[ref[va]]) for trn, va in make_folds(s, sch)] for sch in ("session", "person")}
E = np.load(OOF_DIR / "ensemble_exp018.npz", allow_pickle=True)
names = [str(n) for n in E["names"]]
ENS_B = ["LGBM covariance", "CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)", "ExtraTrees", "SVM", "kNN", "MLP",
         "ET covariance", "SVM covariance"]
OOF = {n: {sch: E[f"oof_{sch}_{i}"] for sch in ("session", "person")} for i, n in enumerate(names)}
TEST = {n: E[f"test_{i}"] for i, n in enumerate(names)}


def ens_scores(members, extra=None):
    out = []
    for sch in ("session", "person"):
        ps = [OOF[n][sch] for n in members] + ([extra[sch]] if extra is not None else [])
        p = np.mean(ps, 0)
        out += [mf1(yr, p.argmax(1)), mf1(yr, hungarian(p, sr))]
    return out


rows = {"ensemble B (9 members)": ens_scores(ENS_B)}
NEWOOF = {}
for name, (Dtr, _) in SETS.items():
    t = time.time()
    NEWOOF[name] = {}
    for sch in ("session", "person"):
        o = np.zeros((len(y), 6))
        for va, p in Parallel(n_jobs=7)(delayed(fit_predict)(Dtr, y, trn, va) for trn, va in FOLDS[sch]):
            o[va] = p
        NEWOOF[name][sch] = o[ref]
    alone = [mf1(yr, NEWOOF[name][sch].argmax(1)) for sch in ("session", "person")]
    alone_h = [mf1(yr, hungarian(NEWOOF[name][sch], sr)) for sch in ("session", "person")]
    rows[f"ET alone: {name}"] = [alone[0], alone_h[0], alone[1], alone_h[1]]
    rows[f"B + ET {name}"] = ens_scores(ENS_B, NEWOOF[name])
    log(f"{name:22s} ET alone session {alone[0]:.3f}/{alone_h[0]:.3f} | person {alone[1]:.3f}/{alone_h[1]:.3f} ({time.time() - t:.0f} s)")
R = pd.DataFrame(rows, index=["sess argmax", "sess Hung", "pers argmax", "pers Hung"]).T
R["mean"] = R.mean(axis=1)
print("\n=== richer covariance features: ExtraTrees alone and added to ensemble B ===")
print(R.round(3).to_string())
R.to_csv(ROOT / "experiments/exp019_fine_covariances.csv")

best = max(SETS, key=lambda k: np.mean(rows[f"B + ET {k}"]))
log(f"best addition: ET on '{best}' -> refit on all sessions for the test set")
mdl = ET().fit(SETS[best][0], y)
p_new = mdl.predict_proba(SETS[best][1])
np.savez(OOF_DIR / "et_fine_cov.npz", oof_session=NEWOOF[best]["session"], oof_person=NEWOOF[best]["person"], test=p_new,
         feature_set=best)
p_te = np.mean([TEST[n] for n in ENS_B] + [p_new], 0)
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[hungarian(p_te, fte)]})
sub.to_csv(ROOT / "submissions/exp019_ensemble_fine_cov.csv", index=False)
p_b = np.mean([TEST[n] for n in ENS_B], 0)
subB = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[hungarian(p_b, fte)]})
subB.to_csv(ROOT / "submissions/exp018_ensemble_B.csv", index=False)
s7 = pd.read_csv(ROOT / "submissions/nb07_pretrained_ens_protocol.csv").gesture.values
log(f"saved exp018_ensemble_B.csv (agreement with nb07 {(subB.gesture.values == s7).mean():.0%}) and "
    f"exp019_ensemble_fine_cov.csv (agreement with nb07 {(sub.gesture.values == s7).mean():.0%}, with B {(sub.gesture.values == subB.gesture.values).mean():.0%})")
