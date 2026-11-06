"""exp007: candidate "jumps", scored on session CV (≈ LB) and person CV (≈ live new users).

1. Riemannian re-centering of multi-band EMG covariance matrices (transfer-learning
   method from EEG BCI): per window, 8x8 spatial covariance in 4 bands; per session,
   re-center at the session's mean covariance (C' = M^-1/2 C M^-1/2), then map to the
   tangent space. Unsupervised; live-capable with a running mean.
2. Rest-relative activation: log-RMS per channel minus the session's resting level
   (20th percentile), i.e. "activation above this person's own baseline".
3. Transductive label propagation inside a recording (batch-only), plus a drift
   diagnostic: can REST windows (all the same label) be told apart by WHEN they were
   recorded? If yes, within-recording similarity partly reflects slow recording
   artefacts, which the organizers explicitly do not want us to exploit.

Run: python -u experiments/exp007_alignment_ideas.py 2>&1 | tee logs/exp007.log
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.cv import balanced_weights, lgb_cv
from src.data import ROOT, guided_segments, load, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.preprocess import FS, filter_emg

tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]; m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
F = cached_extract(X, "train_ok_s01")
Fn = session_normalize_ref(F, s, ref)
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))


# ------------------------------------------------------------------ decoding / scoring
def counts_for(n):
    k = math.ceil(n / 10); return np.array([n - 5 * k] + [k] * 5)


def hungarian(p, cnt):
    sl = np.repeat(np.arange(6), cnt)
    r, c = linear_sum_assignment(-np.log(np.clip(p, 1e-9, None))[:, sl])
    o = np.empty(len(p), int); o[r] = sl[c]; return o


def decode(p, groups):
    out = p.argmax(1).copy()
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g); out[i] = hungarian(p[i], counts_for(len(i)))
    return out


def score(oof):
    return mf1(y[ref], oof[ref].argmax(1)), mf1(y[ref], decode(oof[ref], s[ref]))


RESULTS = []
def report(name, oof_s, oof_p):
    a_s, h_s = score(oof_s); a_p, h_p = score(oof_p)
    RESULTS.append((name, a_s, h_s, a_p, h_p))
    print(f"{name:42s} session {a_s:.3f} → {h_s:.3f} (hungarian) | person {a_p:.3f} → {h_p:.3f}", flush=True)


FOLDS = {sch: [(trn, va[ref[va]]) for trn, va in make_folds(s, sch)] for sch in ("session", "person")}

# ------------------------------------------------------------------ 1. Riemannian features
BANDS = {"full": None, "b20_45": (20, 45), "b65_95": (65, 95), "b95_120": (95, 120)}
SOS = {k: butter(4, v, "bandpass", fs=FS, output="sos") for k, v in BANDS.items() if v}


def window_covs(x):
    e = x[:, :8]; out = []
    for k, v in BANDS.items():
        z = filter_emg(e) if v is None else sosfiltfilt(SOS[k], e - e.mean(0), axis=0, padlen=min(27, len(e) - 1))
        C = z.T @ z / len(z); C += 1e-3 * np.trace(C) / 8 * np.eye(8); out.append(C)
    return np.stack(out)


chunks = np.array_split(np.arange(len(X)), 72)
covs = np.concatenate(Parallel(n_jobs=-1)(delayed(lambda xs: np.stack([window_covs(x) for x in xs]))([X[i] for i in c])
                                         for c in tqdm(chunks, desc="covariances")))


def _fn(C, f):
    w, V = np.linalg.eigh(C); return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


logm = lambda C: _fn(C, np.log)
expm = lambda S: _fn(S, np.exp)
invsqrtm = lambda C: _fn(C, lambda w: 1 / np.sqrt(w))
IU = np.triu_indices(8); WT = np.where(IU[0] == IU[1], 1.0, np.sqrt(2))


def tangent(groups, ref_mask):
    out = np.empty((len(covs), len(BANDS), len(IU[0])))
    for g in np.unique(groups):
        i = groups == g
        P = invsqrtm(expm(logm(covs[i & ref_mask]).mean(0)))          # (bands, 8, 8): session reference^-1/2
        out[i] = logm(P[None] @ covs[i] @ P[None])[..., IU[0], IU[1]] * WT
    return out.reshape(len(covs), -1)


T_global = tangent(np.zeros(len(s)), np.ones(len(s), bool))           # one reference for everybody
T_sess = tangent(s, ref)                                               # each session re-centred on itself


def lr_cv(Z, scheme, C=0.3):
    def run(trn, va):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=4000, class_weight="balanced"))
        clf.fit(Z[trn], y[trn]); return va, clf.predict_proba(Z[va])
    oof = np.zeros((len(y), 6))
    for va, p in Parallel(n_jobs=7)(delayed(run)(trn, va) for trn, va in FOLDS[scheme]): oof[va] = p
    return oof


print("\n== 1. Riemannian tangent-space features + logistic regression ==")
report("LR tangent, global reference", lr_cv(T_global, "session"), lr_cv(T_global, "person"))
oof_lr = {sch: lr_cv(T_sess, sch) for sch in ("session", "person")}
report("LR tangent, per-session re-centred", oof_lr["session"], oof_lr["person"])

# ------------------------------------------------------------------ 2. rest-relative activation
print("\n== 2. LightGBM: baseline vs + Riemannian vs + rest-relative ==")
rr = pd.DataFrame(index=F.index)
cols = [f"hp_logrms_{k}" for k in range(8)] + [c for c in F.columns if c.startswith("imu_logstd_")]
base = F[cols][ref].groupby(s[ref]).quantile(0.2)
act = F[cols].values - base.loc[s].values
for j, c in enumerate(cols): rr["rr_" + c] = act[:, j]
emg_act = act[:, :8]
for k in range(8): rr[f"rr_pat_{k}"] = emg_act[:, k] - emg_act.mean(1)
rr["rr_level"] = emg_act.mean(1)
TS = pd.DataFrame(T_sess, columns=[f"rt_{i}" for i in range(T_sess.shape[1])])


def lgb_both(D):
    return {sch: lgb_cv(D, y, s, folds=FOLDS[sch], sample_weight=balanced_weights(y), params=dict(n_estimators=150))[0]
            for sch in ("session", "person")}


variants = {"LGBM Fn (baseline)": Fn, "LGBM Fn + Riemannian": pd.concat([Fn, TS], axis=1),
            "LGBM Fn + rest-relative": pd.concat([Fn, rr], axis=1),
            "LGBM Fn + Riemannian + rest-relative": pd.concat([Fn, TS, rr], axis=1)}
oof_lgb = {}
for name, D in variants.items():
    oof_lgb[name] = lgb_both(D); report(name, oof_lgb[name]["session"], oof_lgb[name]["person"])

# ------------------------------------------------------------------ blends with the notebook-03 CNN
print("\n== blends (equal weights) ==")
Cn = np.load(ROOT / "data/processed/oof/cnn.npz"); assert (Cn["ref"] == ref).all()
cnn = {"session": Cn["oof_session"], "person": Cn["oof_person"]}
best_lgb = max(oof_lgb, key=lambda k: score(oof_lgb[k]["session"])[1] + score(oof_lgb[k]["person"])[1])
for name, parts in {"LGBM(base) + CNN": [oof_lgb["LGBM Fn (baseline)"], cnn],
                    f"best LGBM + CNN": [oof_lgb[best_lgb], cnn],
                    f"best LGBM + CNN + LR-Riemann": [oof_lgb[best_lgb], cnn, oof_lr]}.items():
    report(name, *[sum(p[sch] for p in parts) / len(parts) for sch in ("session", "person")])
print("best LGBM variant:", best_lgb)

# ------------------------------------------------------------------ 3. drift diagnostic + label propagation
print("\n== 3a. drift diagnostic inside recordings (leave-one-out kNN, chance = 0.20) ==")
seg = guided_segments(tr).set_index("seg_id")
t0 = seg.t0.reindex(m.seg_id.values).values
acc_rest_time, acc_gest = [], []
for g in np.unique(s):
    i = np.flatnonzero(ref & (s == g))
    Z = PCA(10).fit_transform(StandardScaler().fit_transform(Fn.values[i]))
    r_ = y[i] == 0
    block = pd.qcut(t0[i][r_], 5, labels=False)
    knn = KNeighborsClassifier(3)
    acc_rest_time.append(cross_val_score(knn, Z[r_], block, cv=LeaveOneOut()).mean())
    acc_gest.append(cross_val_score(knn, Z[~r_], y[i][~r_], cv=LeaveOneOut()).mean())
print(f"REST windows → which fifth of the recording? {np.mean(acc_rest_time):.2f}   (pure recording drift: same label)")
print(f"GESTURE windows → which gesture?               {np.mean(acc_gest):.2f}   (gesture + drift, since reps are in blocks)")


def propagate(P0, Z, k=7, alpha=0.7, iters=30):
    d, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    sig = np.median(d[:, 1:]) + 1e-9; n = len(Z); Wm = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k); Wm[rows, idx[:, 1:].ravel()] = np.exp(-(d[:, 1:].ravel() / sig) ** 2)
    Wm = np.maximum(Wm, Wm.T); D = Wm.sum(1); S = Wm / np.sqrt(np.outer(D, D) + 1e-12)
    P = P0.copy()
    for _ in range(iters): P = alpha * S @ P + (1 - alpha) * P0
    return P / P.sum(1, keepdims=True)


print("\n== 3b. transductive label propagation inside each held-out recording (batch-only) ==")
base_blend = {sch: (oof_lgb[best_lgb][sch] + cnn[sch]) / 2 for sch in ("session", "person")}
for alpha in (0.5, 0.8):
    out = {}
    for sch in ("session", "person"):
        P = base_blend[sch].copy()
        for g in np.unique(s):
            i = np.flatnonzero(ref & (s == g))
            Z = PCA(15).fit_transform(StandardScaler().fit_transform(Fn.values[i]))
            P[i] = propagate(base_blend[sch][i], Z, alpha=alpha)
        out[sch] = P
    report(f"best LGBM + CNN, + propagation α={alpha}", out["session"], out["person"])

R = pd.DataFrame(RESULTS, columns=["variant", "session_argmax", "session_hungarian", "person_argmax", "person_hungarian"])
R.to_csv(Path(__file__).with_suffix(".csv"), index=False)
print("\n", R.round(3).to_string(index=False))
