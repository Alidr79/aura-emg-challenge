"""exp028: CNN members in the common electrode frame.

exp027 put every recording into one common electrode frame (one orthogonal 8x8 matrix Q per recording) and
added tree / SVM / MLP members on covariance features in that frame. The CNNs are the most valuable family
on the 50 Hz hardware, and they see the same problem from the signal side: after Euclidean alignment (EA)
the channels of every session are whitened, but a new person's channels are still ROTATED relative to the
people the CNN learned from. Here the same Q is applied to the whitened signals,  x <- Q R_s^(-1/2) x,
before the CNN sees them:

  training recordings   Q from their labels (generalised Procrustes of exp027, training folds only)
  held-out recordings   the 3 best label-free frames chosen in exp027; predictions averaged over them

Members (3 seeds each, as exp023): frozen EA-pretrained encoder / LP-FT / scratch. Nested CV for both
schemes with exactly the frames exp027 used in each fold (data/processed/oof/frames_exp027.joblib).
Then the site-aware pipeline of exp027 is re-scored with the aligned CNNs added on the 50 Hz hardware.
Rule fixed in advance: add the set with the best mean of session and person CV (with self-training);
within 0.002 the smaller set wins; if nothing beats E by more than 0.002, keep E.

Run: python -I -u experiments/exp028_cnn_canonical.py 2>&1 | tee logs/exp028.log
"""
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src import adapt
from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.nn import DEVICE, TrainCfg, euclidean_align, predict, prepare, to_device, train_model
from src.preprocess import mains_hz, notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)
pd.set_option("display.width", 250)
OOF = ROOT / "data/processed/oof"
PRE = ROOT / "models/pretrained/emgnet_ext_epn+grab_ea.pt"      # EA-pretrained encoder of exp023 (EPN-612 + GRABMyo, CC BY 4.0)
TMP = ROOT / "models/pretrained/_stage1_exp028.pt"
EMG_LAYERS = ("temporal.", "spatial.", "bn.", "emg_head.")
CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))
SEEDS = (0, 1, 2)
VARIANTS = ("frozen", "lpft", "scratch")
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]
ST = dict(w=0.5, iters=3, C=0.2, dims=(10, 20))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

# ------------------------------------------------------------------ data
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
A = to_device(euclidean_align(prepare(Xm), s, ref))
A_te = to_device(euclidean_align(prepare(Xtem), fte + 100, np.ones(len(Xte), bool)))
FR = joblib.load(OOF / "frames_exp027.joblib")
log(f"{len(y)} windows on {DEVICE}; frames of {len(FR['session'])} + {len(FR['person'])} folds and the test set loaded")


def rotate_emg(Xs: torch.Tensor, q: np.ndarray) -> torch.Tensor:
    """The same windows with the 8 whitened EMG channels expressed in frame q (IMU channels untouched)."""
    out = Xs.clone()
    out[:, :8] = torch.einsum("cd,ndt->nct", to_device(q), Xs[:, :8])
    return out


def to_common_frame(idx: np.ndarray, Q: dict) -> torch.Tensor:
    """Windows idx (training recordings) rotated with their recording's Q."""
    out = A[torch.as_tensor(idx, device=DEVICE)].clone()
    for g, q in Q.items():
        i = torch.as_tensor(np.flatnonzero(s[idx] == g), device=DEVICE)
        if len(i):
            out[i, :8] = torch.einsum("cd,ndt->nct", to_device(q), out[i, :8])
    return out


def members(Xtr, ytr, seed):
    fr, _ = train_model(Xtr, ytr, replace(CFG, init=str(PRE), freeze=EMG_LAYERS, seed=seed))
    torch.save(fr.state_dict(), TMP)
    lp, _ = train_model(Xtr, ytr, replace(CFG, init=str(TMP), init_skip=(), lr=1e-3, epochs=20, seed=seed))
    sc, _ = train_model(Xtr, ytr, replace(CFG, seed=seed))
    return {"frozen": fr, "lpft": lp, "scratch": sc}


# ------------------------------------------------------------------ 1. nested CV with exp027's frames
P = {v: {sch: np.zeros((len(y), 6)) for sch in ("session", "person")} for v in VARIANTS}
n_runs, done = len(SEEDS) * 14, 0
for seed in SEEDS:
    for sch in ("session", "person"):
        for k, (trn, va) in enumerate(make_folds(s, sch)):
            mdl = members(to_common_frame(trn, FR[sch][k]["train"]), y[trn], seed)
            for g, q_top in FR[sch][k]["val"].items():
                vv = va[(s[va] == g) & ref[va]]
                Xv = A[torch.as_tensor(vv, device=DEVICE)]
                for v in VARIANTS:
                    P[v][sch][vv] += np.mean([predict(mdl[v], rotate_emg(Xv, q)) for q in q_top], 0) / len(SEEDS)
            done += 1
            log(f"seed {seed} {sch} fold {k} done ({done}/{n_runs} runs)")

# ------------------------------------------------------------------ 2. final models -> test files that exp027 aligned
TE = {v: np.zeros((len(Xte), 6)) for v in VARIANTS}
for seed in SEEDS:
    mdl = members(to_common_frame(np.arange(len(y)), FR["test"]["train"]), y, seed)
    for f, q_top in FR["test"]["val"].items():
        i = np.flatnonzero(fte == f)
        Xf = A_te[torch.as_tensor(i, device=DEVICE)]
        for v in VARIANTS:
            TE[v][i] += np.mean([predict(mdl[v], rotate_emg(Xf, q)) for q in q_top], 0) / len(SEEDS)
    log(f"final models, seed {seed} done")
TMP.unlink(missing_ok=True)
aligned_files = sorted(FR["test"]["val"])
np.savez_compressed(OOF / "cnn_canonical_exp028.npz", names=np.array(VARIANTS), aligned_files=np.array(aligned_files),
                    **{f"oof_{sch}_{j}": P[v][sch][ref] for sch in ("session", "person") for j, v in enumerate(VARIANTS)},
                    **{f"test_{j}": TE[v] for j, v in enumerate(VARIANTS)})

# ------------------------------------------------------------------ 3. members alone, by site, next to their raw-frame twins
yr, sr = y[ref], s[ref]
sess = np.unique(s)
is60 = np.isin(sr, SIXTY_HZ)
hung = lambda Pm: adapt.decode_files(Pm, sr)
E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)
names, chosen = [str(n) for n in E["names"]], [str(n) for n in E["chosen"]]
TWIN = {"frozen": "EA CNN frozen (3 seeds)", "lpft": "EA CNN LP-FT (3 seeds)", "scratch": "EA CNN scratch (3 seeds)"}
rows = {}
for v in VARIANTS:
    for tag, Pm in ((f"{TWIN[v]}: raw frame (exp023)", {sch: E[f"oof_{sch}_{names.index(TWIN[v])}"] for sch in ("session", "person")}),
                    (f"{TWIN[v]}: common frame", {sch: P[v][sch][ref] for sch in ("session", "person")})):
        rows[tag] = {f"{sch[:4]} {lab}": mf1(yr[k], hung(Pm[sch])[k]) for sch in ("session", "person")
                     for lab, k in (("all", np.ones(len(yr), bool)), ("50 Hz", ~is60), ("60 Hz", is60))}
R1 = pd.DataFrame(rows).T
print("\n=== 1. CNN members alone, protocol decoding (macro F1) ===")
print(R1.round(3).to_string())

# ------------------------------------------------------------------ 4. site-aware pipeline with the aligned CNNs added on 50 Hz
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fn = session_normalize_ref(F, s, ref).to_numpy()
TG, TS = tangent_at(C, reference(C)), tangent_features(C, s, ref)
V = [v[ref] for v in (TS, np.concatenate([Fn, TS], 1), np.concatenate([Fn, TG, TS], 1))]
K = np.load(OOF / "canonical_exp027.npz", allow_pickle=True)
canon = [str(n) for n in K["names"]]
FEATURE_MODELS = [n for n in chosen if "CNN" not in n]


def self_trained(Pm):
    z = np.empty(len(yr), int)
    for zz, idx in Parallel(n_jobs=14)(delayed(lambda g: (adapt.self_train(Pm[sr == g], [v[sr == g] for v in V], **ST), np.flatnonzero(sr == g)))(g) for g in sess):
        z[idx] = zz
    return z


def pipeline(sch, extra):
    """50 Hz recordings: 12 members + 4 canonical members + the aligned CNNs in `extra`; 60 Hz: 7 feature models."""
    base = [E[f"oof_{sch}_{names.index(n)}"] for n in chosen] + [K[f"oof_{sch}_{j}"] for j in range(len(canon))]
    P50 = np.mean(base + [P[v][sch][ref] for v in extra], 0)
    P60 = np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in FEATURE_MODELS], 0)
    return np.where(is60[:, None], P60, P50)


SETS = {"E (exp027)": (), "E + aligned scratch": ("scratch",), "E + aligned LP-FT": ("lpft",), "E + aligned LP-FT + scratch": ("lpft", "scratch"),
        "E + all 3 aligned CNNs": VARIANTS}
Z = {(n, sch): self_trained(pipeline(sch, ex)) for n, ex in SETS.items() for sch in ("session", "person")}
R2 = pd.DataFrame({n: {"members on 50 Hz": 16 + len(ex), "session CV": mf1(yr, Z[(n, "session")]), "person CV": mf1(yr, Z[(n, "person")]),
                       "session 50 Hz": mf1(yr[~is60], Z[(n, "session")][~is60]), "person 50 Hz": mf1(yr[~is60], Z[(n, "person")][~is60])} for n, ex in SETS.items()}).T
R2["mean"] = R2[["session CV", "person CV"]].mean(axis=1)
print("\n=== 2. site-aware pipeline with self-training (C + self-training, LB 0.902: session 0.791, person 0.693) ===")
print(R2.round(3).to_string())
best = R2["mean"].max()
pick = R2[R2["mean"] >= best - 0.002].sort_values(["members on 50 Hz", "mean"], ascending=[True, False]).index[0]
if R2.loc[pick, "mean"] <= R2.loc["E (exp027)", "mean"] + 0.002:
    pick = "E (exp027)"
log(f"rule (best mean, within 0.002 the smaller set, must beat E by more than 0.002) -> {pick}")
per = pd.DataFrame({(sch, n): pd.Series({g: mf1(yr[sr == g], Z[(n, sch)][sr == g]) for g in sess}) for sch in ("session", "person") for n in ("E (exp027)", pick)})
pc = pd.DataFrame({(sch, n): f1_score(yr, Z[(n, sch)], average=None, labels=range(6)) for sch in ("session", "person") for n in dict.fromkeys(("E (exp027)", pick))}, index=CLASSES)
print("\n=== 3. per-class F1 ===")
print(pc.round(3).T.to_string())

# ------------------------------------------------------------------ 5. test set
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
Fn_te = session_normalize_ref(Fte, fte + 100).to_numpy()
TG_te, TS_te = tangent_at(Cte, reference(C)), tangent_features(Cte, fte)
V_te = [TS_te, np.concatenate([Fn_te, TS_te], 1), np.concatenate([Fn_te, TG_te, TS_te], 1)]
extra = SETS[pick]
z_te = np.empty(len(Xte), int)
P_te = np.zeros((len(Xte), 6))
for f in np.unique(fte):
    i = np.flatnonzero(fte == f)
    hz, one = mains_hz([Xte[j] for j in i]), len(i) <= 60
    if hz == 60:
        P_te[i] = np.mean([E[f"test_{names.index(n)}"][i] for n in FEATURE_MODELS], 0)
    elif f in aligned_files:
        P_te[i] = np.mean([E[f"test_{names.index(n)}"][i] for n in chosen] + [K[f"test_{j}"][i] for j in range(len(canon))] + [TE[v][i] for v in extra], 0)
    else:
        P_te[i] = np.mean([E[f"test_{names.index(n)}"][i] for n in chosen], 0)
    z_te[i] = adapt.self_train(P_te[i], [v[i] for v in V_te], **ST) if one else adapt.assign(np.log(np.clip(P_te[i], 1e-9, None)))
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[z_te]})
prev, e27 = pd.read_csv(ROOT / "submissions/exp022_C_selftrain.csv"), pd.read_csv(ROOT / "submissions/exp027_E_frames.csv")
assert (prev.action_id.values == mte.action_id.values).all() and (e27.action_id.values == mte.action_id.values).all()
out = ROOT / "submissions/exp028_frames_cnn.csv"
sub.to_csv(out, index=False)
chg = pd.DataFrame({"vs exp022 (LB 0.902)": pd.Series(sub.gesture.values != prev.gesture.values).groupby(fte).sum(),
                    "vs exp027 E": pd.Series(sub.gesture.values != e27.gesture.values).groupby(fte).sum()})
print("\n=== 4. test set: actions changed per file ===")
print(chg.to_string())
print(pd.crosstab(fte, sub.gesture).reindex(columns=CLASSES, fill_value=0).to_string())
log(f"saved {out.name} (pipeline: {pick}); {(sub.gesture.values != prev.gesture.values).sum()} of {len(sub)} actions differ from exp022_C_selftrain.csv")
np.save(OOF / "exp028_test_probs.npy", P_te)
R1.to_csv(ROOT / "experiments/exp028_cnn_alone.csv")
R2.to_csv(ROOT / "experiments/exp028_pipeline.csv")
per.to_csv(ROOT / "experiments/exp028_per_recording.csv")
log("done")
