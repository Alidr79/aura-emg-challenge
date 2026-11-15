"""exp033: fine-tuning AuraNet - pretrained on 655 external people, then fine-tuned on the Aura recordings.

AuraNet's repository ships no trained weights, so fine-tuning needs a pretrained AuraNet first. Same recipe as exp023
for EMGNet: EMG-EPN-612 + GRABMyo (CC BY 4.0), each external session normalised like ours, one output block per
dataset (the loss only compares logits inside the sample's own label set), 8 epochs, 5% of the people held out.
The network is exp032's chosen configuration (experiments/exp032_chosen.json). External data has no compatible IMU
and no hand pose, so the IMU branch and the pose head do not exist during pretraining and start fresh afterwards.

On our data, 3 seeds each, both CV schemes, then final models on all 28 recordings -> test:
  scratch   chosen configuration, no pretraining (40 epochs)
  frozen    pretrained AuraNet trunk fixed; classifier, IMU branch and pose head trained (40 epochs)
  LP-FT     the frozen model, then everything unlocked at lr 1e-3 (20 epochs)
-> data/processed/oof/auranet_{scratch,frozen,lpft}_3seeds.npz (same format as cnn_ea_*_3seeds.npz)

Run: python -I -u experiments/exp033_auranet_finetune.py 2>&1 | tee logs/exp033.log
"""
import gc
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src import adapt
from src.auranet import AuraNetPlus, pose_targets, robust_scale
from src.data import ROOT, load, make_test_windows, make_train_windows
from src.external import EPN_CLASSES, GRAB_CLASSES, balanced_reference, prepare_emg
from src.folds import make_folds
from src.nn import AugCfg, TrainCfg, euclidean_align, predict, prepare, to_device, train_model
from src.preprocess import notch_mains_all
from src.pretrain import ExternalSet, pretrain

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)
pd.set_option("display.width", 250)
EXT, OOF, EXP = ROOT / "data/processed/external", ROOT / "data/processed/oof", ROOT / "experiments"
PRE = ROOT / "models/pretrained/auranet_ext_epn+grab.pt"
TMP = ROOT / "models/pretrained/_stage1_exp033.pt"
TRUNK = ("temporal.", "bn1.", "spatial.", "bn2.", "sep_dw.", "sep_pw.", "bn3.")
FRESH = ("head.", "imu.", "pose.")
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]
SEEDS = (0, 1, 2)
VARIANTS = ("scratch", "frozen", "lpft")
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

CH = json.loads((EXP / "exp032_chosen.json").read_text())
CFG = TrainCfg(epochs=40, arch=AuraNetPlus, model_kw=CH["model_kw"], aug=AugCfg(**CH["aug"]))
normalise = euclidean_align if CH["input"] == "ea" else robust_scale
log(f"exp032 configuration: input {CH['input']}, model {CH['model_kw']}, aug {CH['aug']}, pose head {CH['aux']}")

# ------------------------------------------------------------------ 1. pretraining on external data
if not PRE.exists():
    Xe, Me = np.load(EXT / "epn612_X.npy"), pd.read_parquet(EXT / "epn612_meta.parquet")
    Ae = normalise(prepare_emg(Xe), Me.session.values, balanced_reference(Me, "noGesture")).astype(np.float16)
    del Xe
    gc.collect()
    Xg, Mg = np.load(EXT / "grabmyo_X.npy"), pd.read_parquet(EXT / "grabmyo_meta.parquet")
    Ag = normalise(prepare_emg(Xg), Mg.session.values, balanced_reference(Mg, "Rest")).astype(np.float16)
    del Xg
    gc.collect()
    log(f"external windows: EPN-612 {len(Ae):,} | GRABMyo {len(Ag):,}")
    person = np.r_[Me.session.values, ("grab_" + Mg.session.str.split("_").str[1]).values]
    rng = np.random.default_rng(0)                                   # same held-out people as exp011 / exp023
    people = np.unique(person)
    held = set(rng.choice(people, int(0.05 * len(people)), replace=False))
    is_val = np.array([p in held for p in person])
    ds = ExternalSet(np.concatenate([Ae, Ag]), np.r_[Me.y.values, Mg.y.values],
                     np.r_[np.zeros(len(Me), int), np.ones(len(Mg), int)], [len(EPN_CLASSES), len(GRAB_CLASSES)])
    del Ae, Ag
    gc.collect()
    pre_kw = {**CH["model_kw"], "imu": False, "n_pose": 0}
    model, hist = pretrain(ds, np.flatnonzero(~is_val), np.flatnonzero(is_val), pre_kw, epochs=8, arch=AuraNetPlus,
                           aug=AugCfg(rot_p=0.3), progress="pretrain AuraNet",
                           on_epoch=lambda h: log(f"pretrain epoch {int(h.epoch.iloc[-1])}/8: loss {h.loss.iloc[-1]:.3f} | "
                                                  f"held-out PEOPLE accuracy EPN-612 {h.acc_0.iloc[-1]:.3f} | GRABMyo {h.acc_1.iloc[-1]:.3f}"))
    torch.save(model.state_dict(), PRE)
    hist.to_csv(EXP / "exp033_pretrain_history.csv", index=False)
    del ds, model
    gc.collect()
    torch.mps.empty_cache()
log(f"pretrained AuraNet: {PRE.name}")

# ------------------------------------------------------------------ 2. our data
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
A = to_device(normalise(prepare(notch_mains_all(X)), s, ref))
A_te = to_device(normalise(prepare(notch_mains_all(Xte)), fte + 100, np.ones(len(Xte), bool)))
POSE = to_device(pose_targets(tr, m)) if CH["aux"] else None


def members(idx, seed):
    aux = None if POSE is None else POSE[idx]
    fr, _ = train_model(A[idx], y[idx], replace(CFG, init=str(PRE), init_skip=FRESH, freeze=TRUNK, seed=seed), aux=aux)
    torch.save(fr.state_dict(), TMP)
    lp, _ = train_model(A[idx], y[idx], replace(CFG, init=str(TMP), init_skip=(), lr=1e-3, epochs=20, seed=seed), aux=aux)
    sc, _ = train_model(A[idx], y[idx], replace(CFG, seed=seed), aux=aux)
    return {"scratch": sc, "frozen": fr, "lpft": lp}


OOFP = {v: {sch: np.zeros((len(y), 6)) for sch in ("session", "person")} for v in VARIANTS}
for seed in SEEDS:
    for sch in ("session", "person"):
        for k, (trn, va) in enumerate(make_folds(s, sch)):
            vv = va[ref[va]]
            for v, mdl in members(trn, seed).items():
                OOFP[v][sch][vv] += predict(mdl, A[vv], CH["crop"]) / len(SEEDS)
        log(f"seed {seed} {sch} CV done")

TE = {v: np.zeros((len(Xte), 6)) for v in VARIANTS}
for seed in SEEDS:
    for v, mdl in members(np.arange(len(y)), seed).items():
        TE[v] += predict(mdl, A_te, CH["crop"]) / len(SEEDS)
    log(f"final models, seed {seed} done")
TMP.unlink(missing_ok=True)
for v in VARIANTS:
    np.savez(OOF / f"auranet_{v}_3seeds.npz", oof_session=OOFP[v]["session"], oof_person=OOFP[v]["person"],
             test=TE[v], ref=ref, y=y, s=s)

# ------------------------------------------------------------------ 3. scores next to the EMGNet members of ensemble C
yr, sr = y[ref], s[ref]
is60 = np.isin(sr, SIXTY_HZ)
E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)
names = [str(n) for n in E["names"]]
MEM = {f"AuraNet+ {v} (3 seeds)": {sch: OOFP[v][sch][ref] for sch in ("session", "person")} for v in VARIANTS}
MEM |= {n: {sch: E[f"oof_{sch}_{names.index(n)}"] for sch in ("session", "person")}
        for n in ("EA CNN scratch (3 seeds)", "EA CNN frozen (3 seeds)", "EA CNN LP-FT (3 seeds)")}
rows = {}
for n, P in MEM.items():
    r = {}
    for sch in ("session", "person"):
        z = adapt.decode_files(P[sch], sr)
        r |= {f"{sch[:4]} argmax": mf1(yr, P[sch].argmax(1)), f"{sch[:4]} Hung": mf1(yr, z),
              f"{sch[:4]} Hung 50 Hz": mf1(yr[~is60], z[~is60]), f"{sch[:4]} Hung 60 Hz": mf1(yr[is60], z[is60])}
    rows[n] = r
R = pd.DataFrame.from_dict(rows, orient="index")
R["mean"] = R[["sess argmax", "sess Hung", "pers argmax", "pers Hung"]].mean(axis=1)
print("\n=== fine-tuned AuraNet+ vs the EMGNet members of ensemble C (macro F1, 3 seeds each) ===")
print(R.round(3).to_string())
R.to_csv(EXP / "exp033_auranet_finetune.csv")
log("saved auranet_{scratch,frozen,lpft}_3seeds.npz")
