"""exp023: Euclidean-aligned CNN members — pretrain on aligned external data, then frozen / LP-FT / scratch.

exp021: Euclidean Alignment (EA) lifted a scratch CNN from 0.577 / 0.417 to 0.623 / 0.476 (session /
person argmax) - as large as the best externally pretrained CNN so far. This experiment combines both:

1. Pretrain the EMG encoder on EMG-EPN-612 + GRABMyo (CC BY 4.0, same recipe as exp011) with EA per
   external session instead of per-channel scaling -> models/pretrained/emgnet_ext_epn+grab_ea.pt
2. On our data (EA per session / per test file), 3 seeds each, both CV schemes + final test models:
     frozen   pretrained EMG layers fixed, classifier + IMU branch trained (40 epochs)
     LP-FT    then everything unlocked at lr 1e-3 (20 epochs)
     scratch  no pretraining (40 epochs)
   -> data/processed/oof/cnn_ea_{frozen,lpft,scratch}_3seeds.npz

Run: python -I -u experiments/exp023_cnn_ea_pretrained.py 2>&1 | tee logs/exp023.log
"""
import gc
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src.data import ROOT, load, make_test_windows, make_train_windows
from src.external import EPN_CLASSES, GRAB_CLASSES, balanced_reference, prepare_emg
from src.folds import make_folds
from src.nn import TrainCfg, euclidean_align, predict, prepare, to_device, train_model
from src.preprocess import notch_mains_all
from src.pretrain import ExternalSet, pretrain

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)
EXT = ROOT / "data/processed/external"
PRE = ROOT / "models/pretrained/emgnet_ext_epn+grab_ea.pt"
TMP = ROOT / "models/pretrained/_stage1_exp023.pt"
EMG_LAYERS = ("temporal.", "spatial.", "bn.", "emg_head.")
CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))
SEEDS = (0, 1, 2)

# ------------------------------------------------------------------ 1. pretraining on aligned external data
if not PRE.exists():
    Xe, Me = np.load(EXT / "epn612_X.npy"), pd.read_parquet(EXT / "epn612_meta.parquet")
    Ae = euclidean_align(prepare_emg(Xe), Me.session.values, balanced_reference(Me, "noGesture")).astype(np.float16)
    del Xe
    gc.collect()
    Xg, Mg = np.load(EXT / "grabmyo_X.npy"), pd.read_parquet(EXT / "grabmyo_meta.parquet")
    Ag = euclidean_align(prepare_emg(Xg), Mg.session.values, balanced_reference(Mg, "Rest")).astype(np.float16)
    del Xg
    gc.collect()
    log(f"aligned external windows: EPN-612 {len(Ae):,} | GRABMyo {len(Ag):,}")
    person = np.r_[Me.session.values, ("grab_" + Mg.session.str.split("_").str[1]).values]
    rng = np.random.default_rng(0)                                   # same held-out people as exp011
    people = np.unique(person)
    held = set(rng.choice(people, int(0.05 * len(people)), replace=False))
    is_val = np.array([p in held for p in person])
    ds = ExternalSet(np.concatenate([Ae, Ag]), np.r_[Me.y.values, Mg.y.values],
                     np.r_[np.zeros(len(Me), int), np.ones(len(Mg), int)], [len(EPN_CLASSES), len(GRAB_CLASSES)])
    del Ae, Ag
    gc.collect()
    model, hist = pretrain(ds, np.flatnonzero(~is_val), np.flatnonzero(is_val), CFG.model_kw, epochs=8,
                           progress="pretrain (EA)",
                           on_epoch=lambda h: log(f"pretrain (EA) epoch {int(h.epoch.iloc[-1])}/8: loss {h.loss.iloc[-1]:.3f} | "
                                                  f"held-out PEOPLE accuracy EPN-612 {h.acc_0.iloc[-1]:.3f} | GRABMyo {h.acc_1.iloc[-1]:.3f}"))
    torch.save(model.state_dict(), PRE)
    hist.to_csv(ROOT / "experiments/exp023_pretrain_history.csv", index=False)
    del ds, model
    gc.collect()
    torch.mps.empty_cache()
log(f"pretrained encoder: {PRE.name}")

# ------------------------------------------------------------------ 2. our data, aligned per session / per test file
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
A = to_device(euclidean_align(prepare(notch_mains_all(X)), s, ref))
A_te = to_device(euclidean_align(prepare(notch_mains_all(Xte)), fte + 100, np.ones(len(Xte), bool)))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))


def members(Xtr, ytr, seed, tag):
    fr, _ = train_model(Xtr, ytr, replace(CFG, init=str(PRE), freeze=EMG_LAYERS, seed=seed), progress=f"{tag} frozen")
    torch.save(fr.state_dict(), TMP)
    lp, _ = train_model(Xtr, ytr, replace(CFG, init=str(TMP), init_skip=(), lr=1e-3, epochs=20, seed=seed), progress=f"{tag} LP-FT")
    sc, _ = train_model(Xtr, ytr, replace(CFG, seed=seed), progress=f"{tag} scratch")
    return {"frozen": fr, "lpft": lp, "scratch": sc}


VARIANTS = ("frozen", "lpft", "scratch")
OOF = {v: {sch: np.zeros((len(y), 6)) for sch in ("session", "person")} for v in VARIANTS}
for seed in SEEDS:
    for sch in ("session", "person"):
        for k, (trn, va) in enumerate(make_folds(s, sch)):
            vv = va[ref[va]]
            for v, mdl in members(A[trn], y[trn], seed, f"seed {seed} {sch} fold {k}").items():
                OOF[v][sch][vv] += predict(mdl, A[vv]) / len(SEEDS)
    log(f"seed {seed} done")
rows = {v: [mf1(y[ref], OOF[v][sch][ref].argmax(1)) for sch in ("session", "person")] for v in VARIANTS}
print("\n=== EA CNN members, 3 seeds, argmax F1 ===")
print(pd.DataFrame(rows, index=["session", "person"]).T.round(3).to_string())

TE = {v: np.zeros((len(Xte), 6)) for v in VARIANTS}
for seed in SEEDS:
    for v, mdl in members(A, y, seed, f"final seed {seed}").items():
        TE[v] += predict(mdl, A_te) / len(SEEDS)
for v in VARIANTS:
    np.savez(ROOT / f"data/processed/oof/cnn_ea_{v}_3seeds.npz", oof_session=OOF[v]["session"], oof_person=OOF[v]["person"],
             test=TE[v], ref=ref, y=y, s=s)
TMP.unlink(missing_ok=True)
pd.DataFrame(rows, index=["session", "person"]).T.to_csv(ROOT / "experiments/exp023_cnn_ea_pretrained.csv")
log("saved cnn_ea_{frozen,lpft,scratch}_3seeds.npz")
