"""exp015: seed-averaged pretrained CNNs (frozen encoder and LP-FT), OOF + test.

Same configs as exp012. 3 seeds per variant for both CV schemes and for the final models.
Saves data/processed/oof/cnn_frozen_3seeds.npz and cnn_lpft_3seeds.npz.

Run: python -I -u experiments/exp015_cnn_seeds.py 2>&1 | tee logs/exp015.log
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.data import ROOT, load, make_test_windows, make_train_windows
from src.folds import make_folds
from src.nn import TrainCfg, predict, prepare, session_scale, to_device, train_model
from src.preprocess import notch_mains_all

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
PRE = ROOT / "models/pretrained/emgnet_ext_epn+grab.pt"
TMP = ROOT / "models/pretrained/_stage1_exp015.pt"
EMG_LAYERS = ("temporal.", "spatial.", "bn.", "emg_head.")
CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))
SEEDS = (0, 1, 2)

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
A = to_device(session_scale(prepare(notch_mains_all(X)), s, ref))
A_te = to_device(session_scale(prepare(notch_mains_all(Xte)), fte + 100, np.ones(len(Xte), bool)))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))


def frozen_and_lpft(Xtr, ytr, seed, tag):
    fr, _ = train_model(Xtr, ytr, replace(CFG, init=str(PRE), freeze=EMG_LAYERS, seed=seed), progress=f"{tag} frozen")
    torch.save(fr.state_dict(), TMP)
    lp, _ = train_model(Xtr, ytr, replace(CFG, init=str(TMP), init_skip=(), lr=1e-3, epochs=20, seed=seed), progress=f"{tag} LP-FT")
    return fr, lp


OOF = {v: {sch: np.zeros((len(y), 6)) for sch in ("session", "person")} for v in ("frozen", "lpft")}
for seed in SEEDS:
    for sch in ("session", "person"):
        for k, (trn, va) in enumerate(make_folds(s, sch)):
            vv = va[ref[va]]
            fr, lp = frozen_and_lpft(A[trn], y[trn], seed, f"seed {seed} {sch} fold {k}")
            OOF["frozen"][sch][vv] += predict(fr, A[vv]) / len(SEEDS)
            OOF["lpft"][sch][vv] += predict(lp, A[vv]) / len(SEEDS)
    log(f"seed {seed} done")
for v in OOF:
    log(f"{v:6s} {len(SEEDS)}-seed CV argmax F1: session {mf1(y[ref], OOF[v]['session'][ref].argmax(1)):.3f} | "
        f"person {mf1(y[ref], OOF[v]['person'][ref].argmax(1)):.3f}")

TE = {"frozen": np.zeros((len(Xte), 6)), "lpft": np.zeros((len(Xte), 6))}
for seed in SEEDS:
    fr, lp = frozen_and_lpft(A, y, seed, f"final seed {seed}")
    TE["frozen"] += predict(fr, A_te) / len(SEEDS)
    TE["lpft"] += predict(lp, A_te) / len(SEEDS)
for v in OOF:
    np.savez(ROOT / f"data/processed/oof/cnn_{v}_3seeds.npz", oof_session=OOF[v]["session"], oof_person=OOF[v]["person"],
             test=TE[v], ref=ref, y=y, s=s)
TMP.unlink(missing_ok=True)
log("saved cnn_frozen_3seeds.npz and cnn_lpft_3seeds.npz")
