"""exp010: retrain the notebook-03 CNN on mains-notched input (50 + 60 Hz and 2nd harmonics).

Same architecture, configuration and folds as notebook 03; the only change is
src.preprocess.notch_mains applied to every raw window first. Saves OOF (session + person CV)
and test probabilities (3 seeds) to data/processed/oof/cnn_notched.npz.

Run: python -u experiments/exp010_cnn_notched.py 2>&1 | tee logs/exp010.log
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import f1_score

from src.data import ROOT, load, make_test_windows, make_train_windows
from src.folds import make_folds
from src.nn import DEVICE, TrainCfg, predict, prepare, session_scale, to_device, train_model
from src.preprocess import notch_mains_all

CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))   # = notebook 03
T0 = time.time()

tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
Xte, mte = make_test_windows(te)

A = session_scale(prepare(notch_mains_all(X)), s, ref)
A_te = session_scale(prepare(notch_mains_all(Xte)), mte.file_id.values + 100, np.ones(len(Xte), bool))
A_gpu, A_te_gpu = to_device(A), to_device(A_te)
print(f"{len(X):,} train windows, {len(Xte)} test actions, device {DEVICE}, {time.time() - T0:.0f} s", flush=True)

OOF = {}
for sch in ("session", "person"):
    o = np.zeros((len(y), 6))
    for k, (trn, va) in enumerate(make_folds(s, sch)):
        vv = va[ref[va]]
        model, _ = train_model(A_gpu[trn], y[trn], CFG, progress=f"{sch} fold {k}")
        o[vv] = predict(model, A_gpu[vv], CFG.aug.crop)
        print(f"  {sch} fold {k}: F1 {f1_score(y[vv], o[vv].argmax(1), average='macro', labels=range(6)):.3f} "
              f"| {time.time() - T0:.0f} s", flush=True)
    OOF[sch] = o
    print(f"{sch} CV macro-F1 (notched CNN): {f1_score(y[ref], o[ref].argmax(1), average='macro', labels=range(6)):.3f}"
          "   (notebook 03 CNN: session 0.567, person 0.408)", flush=True)

p_te = np.zeros((len(A_te), 6))
for seed in range(3):
    model, _ = train_model(A_gpu, y, replace(CFG, seed=seed), progress=f"final model seed {seed}")
    p_te += predict(model, A_te_gpu, CFG.aug.crop) / 3
np.savez(ROOT / "data/processed/oof/cnn_notched.npz", oof_session=OOF["session"], oof_person=OOF["person"],
         test=p_te, ref=ref, y=y, s=s)
print(f"saved cnn_notched.npz | total {time.time() - T0:.0f} s")
