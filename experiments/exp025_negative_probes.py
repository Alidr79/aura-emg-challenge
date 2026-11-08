"""exp025: ideas that did NOT move the needle (kept as findings, so nobody re-tries them blindly).

Testbed: ensemble B's out-of-fold probabilities, or ExtraTrees on the covariance views (TG + TS,
500 trees) as a fast single-model proxy. Every row is scored on both CV schemes.

  A. combining the 9 members differently: geometric mean, power means, per-file rank / z-score
  B. person matching: upweight the held-out session's same-person sessions (oracle) or its 2 nearest
     sessions by Riemannian distance between session means (unsupervised)
  C. "rest is not one class": rest split into sub-classes by the gesture before / after it
  D. Riemannian Procrustes 'stretch' (per-session dispersion) and within-window dynamics
     (covariances of the two halves of each window)
  E. optical hand kinematics (train only) as an intermediate target: EMG -> kinematics regressors
     (nested out-of-fold) stacked into the classifier
  F. aliased mains harmonics (at 250 Hz, 60 Hz harmonics would fold to 70/80/110 Hz ...)
  G. splitting a file into its recordings without labels (would fix normalisation of merged files)

Run: python -I -u experiments/exp025_negative_probes.py 2>&1 | tee logs/exp025.log
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.model_selection import GroupKFold

from src.adapt import assign
from src.data import EMG, ROOT, guided_segments, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds, person_of
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, invsqrtm, logm, reference, tangent_at, tangent_features, window_covs

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF = ROOT / "data/processed/oof"
B_NAMES = ["LGBM covariance", "CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)", "ExtraTrees", "SVM", "kNN", "MLP",
           "ET covariance", "SVM covariance"]
KIN = ["thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up"]
MAINS60 = {10, 11, 15, 16, 22, 23, 24}

tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s, sg = m.y.values, m.file_id.values, m.seg_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
yr, sr = y[ref], s[ref]
Xm = notch_mains_all(X)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fn = session_normalize_ref(F, s, ref).to_numpy(np.float32)
TG, TS = tangent_at(C, reference(C)).astype(np.float32), tangent_features(C, s, ref).astype(np.float32)
E = np.load(OOF / "ensemble_exp018.npz", allow_pickle=True)
names = [str(n) for n in E["names"]]
OB = {sch: np.stack([E[f"oof_{sch}_{names.index(n)}"] for n in B_NAMES]) for sch in ("session", "person")}
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))
FOLDS = {sch: [(trn, va[ref[va]]) for trn, va in make_folds(s, sch)] for sch in ("session", "person")}
COLS = ["sess argmax", "sess Hung", "pers argmax", "pers Hung"]
ROWS = []


def hungarian(p, groups=sr):
    out = np.empty(len(p), int)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        out[i] = assign(np.log(np.clip(p[i], 1e-9, None)))
    return out


def score4(ps, pp):
    return [mf1(yr, ps.argmax(1)), mf1(yr, hungarian(ps)), mf1(yr, pp.argmax(1)), mf1(yr, hungarian(pp))]


def add(probe, variant, sc):
    ROWS.append(dict(probe=probe, variant=variant, **dict(zip(COLS, sc))))
    log(f"{probe:28s} {variant:48s} " + " ".join(f"{v:.3f}" for v in sc))


ET = lambda **kw: ExtraTreesClassifier(500, max_features=0.1, min_samples_leaf=3, class_weight="balanced", n_jobs=1,
                                       random_state=2, **kw)


def et_cv(D, yy=None, collapse_rest=False):
    """ExtraTrees out-of-fold on both schemes -> (session, person) probabilities on the eval windows."""
    yy = y if yy is None else yy
    n_out = yy.max() + 1

    def fit(trn, va):
        mdl = ET().fit(D[trn], yy[trn])
        p = np.zeros((len(va), n_out))
        p[:, mdl.classes_] = mdl.predict_proba(D[va])
        return va, p
    out = []
    for sch in ("session", "person"):
        o = np.zeros((len(y), n_out))
        for va, p in Parallel(n_jobs=14)(delayed(fit)(trn, va) for trn, va in FOLDS[sch]):
            o[va] = p
        o = o[ref]
        if collapse_rest:
            p6 = o[:, :6].copy()
            p6[:, 0] += o[:, 6:].sum(1)
            o = p6 / p6.sum(1, keepdims=True)
        out.append(o)
    return out


D_cov = np.concatenate([TG, TS], 1)
base_et = et_cv(D_cov)
add("baseline", "ExtraTrees on TG+TS (500 trees)", score4(*base_et))
add("baseline", "ensemble B", score4(OB["session"].mean(0), OB["person"].mean(0)))

# ------------------------------------------------------------------ A. combination rules


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def combine(Pk, how):
    if how == "geometric mean":
        return softmax(np.log(np.clip(Pk, 1e-6, None)).mean(0))
    if how.startswith("power"):
        a = float(how.split()[1])
        Q = Pk ** a
        return (Q / Q.sum(-1, keepdims=True)).mean(0)
    out = np.zeros(Pk.shape[1:])
    for g in np.unique(sr):
        i = sr == g
        if how == "per-file ranks":
            out[i] = (Pk[:, i].argsort(1).argsort(1) / i.sum()).mean(0)
        else:
            L = np.log(np.clip(Pk[:, i], 1e-6, None))
            out[i] = ((L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-9)).mean(0)
    return softmax(out) if how == "per-file z-scores" else out / out.sum(-1, keepdims=True)


for how in ("geometric mean", "power 0.5", "power 2", "per-file ranks", "per-file z-scores"):
    add("A. combination rule", how, score4(combine(OB["session"], how), combine(OB["person"], how)))

# ------------------------------------------------------------------ B. person matching (session CV only)
Ms = {g: reference(C, (s == g) & ref) for g in np.unique(s)}


def sess_dist(a, b):
    P = invsqrtm(Ms[a])
    return np.sqrt((logm(P @ Ms[b] @ P) ** 2).sum((-1, -2))).sum()


fold_of = {g: k for k, (trn, va) in enumerate(make_folds(s, "session")) for g in np.unique(s[va])}
folds_s = make_folds(s, "session")


def weighted(g, mode, w):
    trn = folds_s[fold_of[g]][0]
    te_ = np.flatnonzero((s == g) & ref)
    sw = np.ones(len(trn))
    if mode == "same person (oracle)":
        sw[np.array([person_of(g) == person_of(h) for h in s[trn]])] = w
    else:
        near = sorted(np.unique(s[trn]), key=lambda h: sess_dist(g, h))[:2]
        sw[np.isin(s[trn], near)] = w
    return te_, ET().fit(D_cov[trn], y[trn], sample_weight=sw).predict_proba(D_cov[te_])


for mode, w in (("same person (oracle)", 10), ("2 nearest sessions (unsupervised)", 10)):
    Pw = np.zeros((len(y), 6))
    for te_, p in Parallel(n_jobs=14)(delayed(weighted)(g, mode, w) for g in np.unique(s)):
        Pw[te_] = p
    o = Pw[ref]
    add("B. person matching", f"{mode}, weight {w} (session CV only)", [mf1(yr, o.argmax(1)), mf1(yr, hungarian(o)), np.nan, np.nan])

# ------------------------------------------------------------------ C. rest sub-classes
seg = guided_segments(tr).set_index("seg_id")
gest = seg.label.where(seg.label != "rest")
ctx = {"previous": gest.groupby(seg.file_id).transform(lambda b: b.ffill()).fillna("start"),
       "next": gest.groupby(seg.file_id).transform(lambda b: b.bfill()).fillna("end")}
for name, c in ctx.items():
    cw = c.reindex(sg).values
    sub = {k: 6 + i for i, k in enumerate(sorted(set(cw[y == 0])))}
    yy = y.copy()
    yy[y == 0] = [sub[v] for v in cw[y == 0]]
    add("C. rest sub-classes", f"rest split by the {name} gesture ({yy.max() + 1} classes)", score4(*et_cv(D_cov, yy, True)))

# ------------------------------------------------------------------ D. stretch and within-window dynamics
TSs = TS.copy()
for g in np.unique(s):
    i = s == g
    for b in range(4):
        sl = slice(36 * b, 36 * b + 36)
        TSs[i, sl] /= np.sqrt((TS[i & ref, sl] ** 2).sum(1).mean()) + 1e-9
add("D. alignment / dynamics", "Riemannian Procrustes stretch of TS", score4(*et_cv(np.concatenate([TG, TSs], 1))))


def halves(xs):
    return np.stack([np.stack([window_covs(x[:len(x) // 2]), window_covs(x[len(x) // 2:])]) for x in xs])


H = np.concatenate(Parallel(n_jobs=-1)(delayed(halves)([Xm[i] for i in c]) for c in np.array_split(np.arange(len(Xm)), 72)))
H1, H2 = np.zeros_like(TS), np.zeros_like(TS)
for g in np.unique(s):
    i = s == g
    Mg = reference(C, i & ref)
    H1[i], H2[i] = tangent_at(H[i, 0], Mg), tangent_at(H[i, 1], Mg)
add("D. alignment / dynamics", "+ change between window halves (TS 2nd - 1st)", score4(*et_cv(np.concatenate([TG, TS, H2 - H1], 1))))

# ------------------------------------------------------------------ E. optical kinematics as an intermediate target
t, fid, Kraw = tr.t.to_numpy(), tr.file_id.to_numpy(), tr[KIN].to_numpy(np.float64)
start = {f: np.flatnonzero(fid == f)[0] for f in np.unique(fid)}
tf = {f: t[fid == f] for f in np.unique(fid)}
K = np.zeros((len(m), len(KIN)))
for j, (f, si, off) in enumerate(zip(m.file_id.values, sg, m.offset.values)):
    a0 = seg.t0[si] + off
    K[j] = np.nanmean(Kraw[start[f] + np.searchsorted(tf[f], a0, "left"): start[f] + np.searchsorted(tf[f], a0 + 1.4, "right")], 0)
K = np.where(np.isnan(K), np.nanmean(K, 0), K).astype(np.float32)
Dall = np.concatenate([Fn, TG, TS], 1)
REG = lambda: ExtraTreesRegressor(200, max_features=0.1, min_samples_leaf=5, n_jobs=1, random_state=0)


def stacked(trn, va):
    inner = np.zeros((len(trn), K.shape[1]), np.float32)
    for itr, iva in GroupKFold(4).split(trn, groups=s[trn]):
        inner[iva] = REG().fit(Dall[trn[itr]], K[trn[itr]]).predict(Dall[trn[iva]])
    kva = REG().fit(Dall[trn], K[trn]).predict(Dall[va])
    mdl = ET().fit(np.concatenate([D_cov[trn], inner], 1), y[trn])
    return va, mdl.predict_proba(np.concatenate([D_cov[va], kva], 1)), kva


Pk, R2 = [], {}
for sch in ("session", "person"):
    o, kv = np.zeros((len(y), 6)), np.zeros_like(K)
    for va, p, kva in Parallel(n_jobs=7)(delayed(stacked)(trn, va) for trn, va in FOLDS[sch]):
        o[va], kv[va] = p, kva
    Pk.append(o[ref])
    R2[sch] = 1 - ((kv[ref] - K[ref]) ** 2).mean(0) / K[ref].var(0)
add("E. hand kinematics", "ET on TG+TS + predicted kinematics (nested)", score4(*Pk))
log("EMG -> kinematics R^2 (session / person CV): " + ", ".join(f"{k} {R2['session'][i]:.2f}/{R2['person'][i]:.2f}" for i, k in enumerate(KIN)))
add("E. hand kinematics", "ensemble B + that model as a 10th member",
    score4((9 * OB["session"].mean(0) + Pk[0]) / 10, (9 * OB["person"].mean(0) + Pk[1]) / 10))

R = pd.DataFrame(ROWS)
R["mean"] = R[COLS].mean(axis=1)
print("\n=== probes (rows marked baseline are the reference points) ===")
print(R.round(3).to_string(index=False))
R.to_csv(ROOT / "experiments/exp025_negative_probes.csv", index=False)

# ------------------------------------------------------------------ F. aliased mains harmonics


def peaks(x, nper):
    x = x - x.mean(0)
    f, P = welch(x, fs=250, nperseg=nper, nfft=max(nper, 500), axis=0)
    P = np.median(P / P.sum(0, keepdims=True), 1)
    return {c: 10 * np.log10(P[np.argmin(abs(f - c))] / np.median(P[(abs(f - c) > 2) & (abs(f - c) < 6)])) for c in range(10, 125, 10)}


A = {f"train {g}": peaks(d[EMG].to_numpy(np.float64), 2048) for g, d in tr.groupby("file_id")}
for g, d in te.groupby("file_id"):
    ps = [peaks(a[EMG].to_numpy(np.float64)[:300], 300) for _, a in d.groupby("action_id")]
    A[f"test {g}"] = {c: np.mean([p[c] for p in ps]) for c in ps[0]}
A = pd.DataFrame(A).T
print("\n=== F. line peaks (dB above the local floor) at every 10 Hz: only 50 or 60 + 120 Hz appear ===")
print(A.round(1).to_string())
A.to_csv(ROOT / "experiments/exp025_line_peaks.csv")

# ------------------------------------------------------------------ G. splitting merged recordings without labels
TGr = TG[ref]
mains = {g: 60 if g in MAINS60 else 50 for g in np.unique(s)}
pairs = [(a, b) for a, b in itertools.permutations(np.unique(sr), 2) if mains[a] == mains[b]]
rng = np.random.default_rng(0)
pairs = [pairs[i] for i in rng.choice(len(pairs), 120, replace=False)] + \
        [(a, b) for a, b in itertools.permutations(np.unique(sr), 2) if person_of(a) == person_of(b) and mains[a] == mains[b]]
G = []
for a, b in pairs:
    idx = np.concatenate([np.flatnonzero(sr == a), np.flatnonzero(sr == b)[:50]])
    truth = np.r_[np.zeros((sr == a).sum()), np.ones(len(idx) - (sr == a).sum())]
    Z = (TGr[idx] - TGr[idx].mean(0)) / (TGr[idx].std(0) + 1e-9)
    lab = KMeans(2, n_init=20, random_state=0).fit_predict(PCA(10, random_state=0).fit_transform(Z))
    G.append(dict(same_person=person_of(a) == person_of(b), ARI=adjusted_rand_score(truth, lab)))
G = pd.DataFrame(G)
print("\n=== G. 2-way k-means split of merged sessions (adjusted Rand index; 1 = perfect) ===")
print(G.groupby("same_person").ARI.describe()[["count", "mean", "25%", "50%"]].round(2).to_string())
G.to_csv(ROOT / "experiments/exp025_recording_split.csv", index=False)
log("done")
