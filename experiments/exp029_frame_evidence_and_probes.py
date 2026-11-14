"""exp029: evidence for the electrode-frame finding, its ceiling, and what did NOT work this round.

All parts use one fast probe model (ExtraTrees, 400 trees, on covariance tangent features unless stated)
scored with session CV and person CV, argmax and protocol decoding. Nothing here touches the test set.

A. Evidence
   A1 one row per recording: mains line, gravity axis, IMU update interval, EMG level -> two hardware
      setups and bands worn both ways round.
   A2 transfer under channel transforms: train on the 13 recordings of the largest consistent group
      (50 Hz mains, gravity x < 0), test every other 50 Hz recording under the 16 ways to turn / mirror a
      ring of 8 electrodes. Control: the same for the 13 recordings themselves (their person held out).
B. Ceiling: if the frame of a new person were known. Frames fitted on HALF of a recording's segments (with
   labels) are applied to the other half, so no window is aligned with its own label.
C. Negative probes
   C1 re-referencing: log-variance of all 28 channel differences; common-average-referenced covariances
   C2 spatial removal of mains-dominated components (generalised eigenvectors of line vs broadband covariance)
   C3 training only on windows from the hold phase
   C4 cross-site transfer per feature group (train on 50 Hz recordings, test on 60 Hz recordings)

Run: python -I -u experiments/exp029_frame_evidence_and_probes.py 2>&1 | tee logs/exp029.log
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
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

from src import adapt, frames
from src.data import EMG, ROOT, load, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds, person_of
from src.preprocess import FS, mains_hz, notch_mains_all
from src.riemann import _IU, _W, cached_covariances, logm, reference, tangent_at, tangent_features

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 250)
EXP = ROOT / "experiments"
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))
ET = lambda n_jobs=2, seed=0: ExtraTreesClassifier(400, max_features="sqrt", min_samples_leaf=3, class_weight="balanced", n_jobs=n_jobs, random_state=seed)

# ------------------------------------------------------------------ data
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
Fn = session_normalize_ref(F, s, ref)
TG, TS = tangent_at(C, reference(C)), tangent_features(C, s, ref)
T = frames.to_mat(TS)
sess = np.unique(s)
yr, sr = y[ref], s[ref]
log(f"{len(y)} windows, {ref.sum()} reference windows, {len(sess)} recordings")


def cv(Vtr, Vva=None, train_mask=None, schemes=("session", "person")):
    """ExtraTrees CV: fit on Vtr rows of the training folds, predict Vva rows (default Vtr) of the held-out reference windows."""
    Vtr = np.asarray(Vtr, np.float32)
    Vva = Vtr if Vva is None else np.asarray(Vva, np.float32)
    out = {}
    for sch in schemes:
        def fit(trn, va):
            trn = trn if train_mask is None else trn[train_mask[trn]]
            return va, ET().fit(Vtr[trn], y[trn]).predict_proba(Vva[va])
        o = np.zeros((len(y), 6))
        for va, p in Parallel(n_jobs=7)(delayed(fit)(trn, va[ref[va]]) for trn, va in make_folds(s, sch)):
            o[va] = p
        o = o[ref]
        out[f"{sch[:4]} argmax"], out[f"{sch[:4]} Hung"] = mf1(yr, o.argmax(1)), mf1(yr, adapt.decode_files(o, sr))
    return out


# ------------------------------------------------------------------ A1. the recordings
g_ = tr.groupby("file_id")
rest_lvl = F.loc[ref & (y == 0), [f"hp_logrms_{k}" for k in range(8)]].mean(1).groupby(s[ref & (y == 0)]).mean()
A1 = pd.DataFrame({
    "person": [person_of(g) for g in sess],
    "mains Hz": [mains_hz([X[i] for i in np.flatnonzero((s == g) & ref)]) for g in sess],
    "gravity x (g)": g_.ax.median().round(2).values,
    "IMU update every (samples)": (1 / g_.imu_new.mean()).round(1).values,
    "largest |DC offset| (1000 counts)": g_[EMG].median().abs().max(axis=1).div(1000).round(0).values,
    "rest level (mean log RMS)": rest_lvl.reindex(sess).round(2).values,
}, index=pd.Index(sess, name="recording"))
print("\n=== A1. the 28 recordings ===")
print(A1.to_string())
A1.to_csv(EXP / "exp029_recordings.csv")

# ------------------------------------------------------------------ A2. transfer under channel transforms
DIH = frames.dihedral()
DIH_NAME = [f"{'mirror' if f else 'turn'} {k}" for f in (0, 1) for k in range(8)]
maj = [g for g in sess if A1.loc[g, "mains Hz"] == 50 and A1.loc[g, "gravity x (g)"] < 0]
other = [g for g in sess if A1.loc[g, "mains Hz"] == 50 and g not in maj]


def feats(Cx, Mg):
    return np.concatenate([tangent_at(Cx, Mg), tangent_features(Cx, np.zeros(len(Cx)))], 1).astype(np.float32)


def transfer(test_sessions, train_sessions):
    trn = np.isin(s, train_sessions)
    Mg = reference(C[trn])
    mdl = ET(14).fit(np.concatenate([tangent_at(C[trn], Mg), tangent_features(C[trn], s[trn], ref[trn])], 1).astype(np.float32), y[trn])
    rows = {}
    for g in test_sessions:
        i = np.flatnonzero((s == g) & ref)
        rows[g] = {}
        for nm, Pm in zip(DIH_NAME, DIH):
            idx = Pm.argmax(1)                                # the channel order this transform reads
            p = mdl.predict_proba(feats(C[i][:, :, idx][:, :, :, idx], Mg))
            rows[g][nm] = mf1(y[i], adapt.assign(np.log(np.clip(p, 1e-9, None))))
    return pd.DataFrame(rows).T


A2 = pd.concat({"other 50 Hz recordings (model: the 13 majority recordings)": transfer(other, maj),
                "control: majority recording, its person held out": pd.concat([transfer([g], [h for h in maj if person_of(h) != person_of(g)]) for g in maj])})
A2s = pd.DataFrame({"as recorded (turn 0)": A2["turn 0"], "best transform": A2.idxmax(axis=1), "F1 at best": A2.max(axis=1)})
A2s["gain"] = A2s["F1 at best"] - A2s["as recorded (turn 0)"]
print("\n=== A2. macro F1 (protocol decoding) when the channels are read in another order ===")
print(A2s.round(2).to_string())
A2.to_csv(EXP / "exp029_transfer_transforms.csv")
log("A done")

# ------------------------------------------------------------------ B. ceiling: frame known from the other half of the recording
L = {g: frames.class_means(T[(s == g) & ref], y[(s == g) & ref]) for g in sess}
grp = frames.frame_groups(L)
Q, templates, _ = frames.fit_frames(T[ref], y[ref], s[ref])
half = m.groupby(["file_id", "y"]).seg_id.rank(method="dense").astype(int).values % 2        # alternate segments of each class
Tc = frames.apply_frames(T, s, Q)                                                           # training side: all labels
Tv = np.empty_like(T)                                                                       # held-out side: other half's labels
for G in sorted(set(grp.values())):
    mem = [g for g in sess if grp[g] == G]
    R = np.mean([frames.rotate(L[h], Q[h]) for h in sess if grp[h] != G], 0).reshape(-1, 8, 8)
    inG = np.isin(s, mem)
    for h in (0, 1):
        Lh = np.mean([frames.class_means(T[(s == g) & ref & (half == h)], y[(s == g) & ref & (half == h)]) for g in mem], 0)
        q = frames.congruence_fit(Lh.reshape(-1, 8, 8), R, starts=DIH)[0]
        Tv[inG & (half != h)] = frames.rotate(T[inG & (half != h)], q)
vec = frames.to_vec
B = pd.DataFrame({
    "covariance view, raw frame [TG, TS]": cv(np.c_[TG, TS]),
    "+ common frame, new recording's frame from the OTHER half of its segments": cv(np.c_[TG, TS, vec(Tc)], np.c_[TG, TS, vec(Tv)]),
}).T
print("\n=== B. ceiling of frame alignment for one ExtraTrees model (frame known without using the scored windows) ===")
print(B.round(3).to_string())
B.to_csv(EXP / "exp029_ceiling.csv")
log("B done")

# ------------------------------------------------------------------ C. negative probes
rows = {"covariance view [TG, TS] (reference)": cv(np.c_[TG, TS])}
# C1 re-referencing
iu = np.triu_indices(8, 1)
d = np.einsum("nbii->nbi", C)
PV = np.log(d[:, :, iu[0]] + d[:, :, iu[1]] - 2 * C[:, :, iu[0], iu[1]] + 1e-9).reshape(len(C), -1)
PVn = session_normalize_ref(pd.DataFrame(PV), s, ref).to_numpy()
H = np.linalg.svd(np.eye(8) - 1 / 8)[0][:, :7]
Cc = np.einsum("ia,nbij,jc->nbac", H, C, H)
iu7 = np.triu_indices(7)
w7 = np.where(iu7[0] == iu7[1], 1.0, np.sqrt(2))


def tangent7(groups):
    out = np.empty((len(Cc), Cc.shape[1] * len(iu7[0])))
    for g in np.unique(groups):
        i = groups == g
        M = np.array([logm(Cc[i & ref, b]).mean(0) for b in range(Cc.shape[1])])
        wv, Vv = np.linalg.eigh(M)
        Pm = (Vv * np.exp(-0.5 * wv)[..., None, :]) @ np.swapaxes(Vv, -1, -2)               # exp(-M/2) = mean^(-1/2)
        out[i] = (logm(Pm[None] @ Cc[i] @ Pm[None])[..., iu7[0], iu7[1]] * w7).reshape(i.sum(), -1)
    return out


rows["C1 + log-variance of the 28 channel differences"] = cv(np.c_[TG, TS, PVn])
rows["C1 channel differences alone"] = cv(PVn)
rows["C1 common-average-referenced covariances alone (re-centred)"] = cv(tangent7(s))
rows["   re-centred covariances alone [TS] (reference for C1/C2)"] = cv(TS)

# C2 spatial removal of mains-dominated components
bp = butter(4, (20, 115), "bandpass", fs=FS, output="sos")
nb = {50: butter(3, (48.5, 51.5), "bandpass", fs=FS, output="sos"), 60: butter(3, (58.5, 61.5), "bandpass", fs=FS, output="sos")}


def line_covs(xs, hz):
    out = np.zeros((2, 8, 8))
    for x in xs:
        e = x[:, :8].astype(np.float64)
        e = e - e.mean(0)
        b, z = sosfiltfilt(bp, e, axis=0, padlen=27), sosfiltfilt(nb[hz], e, axis=0, padlen=27)
        out[0] += b.T @ b / len(b)
        out[1] += z.T @ z / len(z)
    return out / len(xs)


def clean_tangent(tau):
    out, ks = np.zeros((len(C), C.shape[1] * len(_IU[0]))), {}
    for g in sess:
        i = s == g
        M, N = line_covs([X[j] for j in np.flatnonzero(i & ref)], A1.loc[g, "mains Hz"])
        lam, W = eigh(N, M)                                    # share of each component's broadband power that sits in the mains line
        lam, W = lam[::-1], W[:, ::-1]
        k = min(int((lam > tau).sum()), 4)
        ks[g] = k
        Pk = np.eye(8) - (M @ W[:, :k]) @ W[:, :k].T           # project the k most line-dominated components out
        Cg = Pk[None, None] @ C[i] @ Pk.T[None, None]
        blocks = []
        for b in range(C.shape[1]):
            wv, U = np.linalg.eigh(Cg[ref[i], b].mean(0))
            U, wv = U[:, k:], wv[k:]
            S = np.einsum("ia,nij,jb->nab", U / np.sqrt(wv), Cg[:, b], U / np.sqrt(wv))
            blocks.append((U[None] @ logm(S) @ U.T[None])[:, _IU[0], _IU[1]] * _W)
        out[i] = np.concatenate(blocks, 1)
    return out, ks


TSclean, ks = clean_tangent(0.3)
rows[f"C2 re-centred covariances after removing mains-dominated components (median {int(np.median(list(ks.values())))} of 8)"] = cv(TSclean)
rows["C2 raw-frame view + the cleaned covariances"] = cv(np.c_[TG, TS, TSclean])

# C3 training positions (all 446 features of the ExtraTrees member)
V446 = np.c_[Fn.to_numpy(), TG, TS]
off, rp = m.offset.values, m.rel_pos.values
rows["all 446 features, every window position (reference for C3)"] = cv(V446)
rows["C3 gesture windows starting >= 0.5 s after the prompt"] = cv(V446, train_mask=(y == 0) | (off >= 0.5) | ref)
rows["C3 gesture windows at relative position 0.3-0.9"] = cv(V446, train_mask=(y == 0) | ((rp >= 0.3) & (rp <= 0.9)) | ref)
Cn = pd.DataFrame(rows).T
print("\n=== C1-C3. negative probes (ExtraTrees, macro F1) ===")
print(Cn.round(3).to_string())
Cn.to_csv(EXP / "exp029_negative_probes.csv")

# C4 cross-site transfer per feature group
is60 = A1["mains Hz"].reindex(s).values == 60
cols = {p: [c for c in Fn.columns if c.startswith(p)] for p in ("hp_", "lf_", "imu_")}
VIEWS = {"EMG 20-115 Hz hand-crafted": Fn[cols["hp_"]].to_numpy(), "EMG < 20 Hz hand-crafted": Fn[cols["lf_"]].to_numpy(),
         "IMU hand-crafted": Fn[cols["imu_"]].to_numpy(), "covariances [TG, TS]": np.c_[TG, TS], "all 446 features": V446}
C4 = {}
for nm, Vv in VIEWS.items():
    Vv = Vv.astype(np.float32)
    trn, va = np.flatnonzero(~is60), np.flatnonzero(is60 & ref)
    p = ET(14).fit(Vv[trn], y[trn]).predict_proba(Vv[va])
    C4[nm] = {"60 Hz recordings, trained on 50 Hz only": mf1(y[va], adapt.decode_files(p, s[va])), **{f"person CV ({k})": v for k, v in cv(Vv, schemes=("person",)).items() if "Hung" in k}}
C4 = pd.DataFrame(C4).T
print("\n=== C4. the two sites do not transfer (protocol decoding; chance is about 0.17) ===")
print(C4.round(3).to_string())
C4.to_csv(EXP / "exp029_cross_site.csv")
log("done")
