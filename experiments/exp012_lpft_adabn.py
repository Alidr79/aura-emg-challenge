"""exp012: amplify the external pretraining (exp011): LP-FT and AdaBN.

Starting point: the EMG encoder pretrained on 655 external people (exp011,
models/pretrained/emgnet_ext_epn+grab.pt). Per fold, three CNNs are trained on our data:
  scratch : random init (control; same config as exp010)
  frozen  : pretrained EMG layers fixed, IMU branch + classifier learn (exp011's best)
  LP-FT   : continue from the frozen model with ALL layers unlocked, lr 1e-3, 20 epochs
            (linear-probe-then-fine-tune, Kumar et al. 2022: keeps pretrained features,
            better out-of-distribution accuracy than plain fine-tuning)
Each is scored with plain prediction and with AdaBN (BatchNorm statistics re-estimated on
the held-out session's own unlabeled windows), alone and inside the ensemble with the
notched covariance LightGBM.

Run: python -I -u experiments/exp012_lpft_adabn.py 2>&1 | tee logs/exp012.log
"""
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

from src.data import ROOT, load, make_test_windows, make_train_windows
from src.folds import make_folds
from src.nn import TrainCfg, predict, predict_adabn, prepare, session_scale, to_device, train_model
from src.preprocess import notch_mains_all

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)
PRE = ROOT / "models/pretrained/emgnet_ext_epn+grab.pt"
TMP = ROOT / "models/pretrained/_stage1.pt"
EMG_LAYERS = ("temporal.", "spatial.", "bn.", "emg_head.")
CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))
CFG_FROZEN = replace(CFG, init=str(PRE), freeze=EMG_LAYERS)
CFG_FT = replace(CFG, init=str(TMP), init_skip=(), lr=1e-3, epochs=20)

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
log(f"{len(X):,} windows ready")


def fit_all(Xtr, ytr, tag, seed=0):
    """scratch, frozen and LP-FT models for one training set."""
    sc, _ = train_model(Xtr, ytr, replace(CFG, seed=seed), progress=f"{tag} scratch")
    fr, _ = train_model(Xtr, ytr, replace(CFG_FROZEN, seed=seed), progress=f"{tag} frozen")
    torch.save(fr.state_dict(), TMP)
    lp, _ = train_model(Xtr, ytr, replace(CFG_FT, seed=seed), progress=f"{tag} LP-FT")
    return {"scratch": sc, "frozen": fr, "LP-FT": lp}


OOF = {}
for sch in ("session", "person"):
    for k, (trn, va) in enumerate(make_folds(s, sch)):
        vv = va[ref[va]]
        models = fit_all(A[trn], y[trn], f"{sch} fold {k}")
        for name, mdl in models.items():
            for mode in ("plain", "AdaBN"):
                o = OOF.setdefault((name, mode, sch), np.zeros((len(y), 6)))
                o[vv] = predict(mdl, A[vv]) if mode == "plain" else predict_adabn(mdl, A[vv], s[vv])
    for name in ("scratch", "frozen", "LP-FT"):
        log(f"{sch:7s} CV argmax F1 | {name:8s} plain {mf1(y[ref], OOF[(name, 'plain', sch)][ref].argmax(1)):.3f} "
            f"| AdaBN {mf1(y[ref], OOF[(name, 'AdaBN', sch)][ref].argmax(1)):.3f}")


def hungarian(p, groups):
    out = p.argmax(1).copy()
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        n = len(i)
        kk = math.ceil(n / 10)
        sl = np.repeat(np.arange(6), [n - 5 * kk] + [kk] * 5)
        r, c = linear_sum_assignment(-np.log(np.clip(p[i], 1e-9, None))[:, sl])
        out[i[r]] = sl[c]
    return out


LG = np.load(ROOT / "data/processed/oof/lgbm_riemann_notched.npz")
rows = []
for name in ("scratch", "frozen", "LP-FT"):
    for mode in ("plain", "AdaBN"):
        r = {"CNN": name, "prediction": mode,
             "CNN session": mf1(y[ref], OOF[(name, mode, "session")][ref].argmax(1)),
             "CNN person": mf1(y[ref], OOF[(name, mode, "person")][ref].argmax(1))}
        best = None
        for w in np.round(np.linspace(0, 1, 11), 1):
            sc = []
            for sch in ("session", "person"):
                p = (w * OOF[(name, mode, sch)] + (1 - w) * LG[f"oof_{sch}"])[ref]
                sc += [mf1(y[ref], p.argmax(1)), mf1(y[ref], hungarian(p, s[ref]))]
            if best is None or np.mean(sc) > np.mean(best[1]):
                best = (w, sc)
        r.update({"w": best[0], "ens sess argmax": best[1][0], "ens sess Hung": best[1][1],
                  "ens pers argmax": best[1][2], "ens pers Hung": best[1][3], "ens mean": np.mean(best[1])})
        rows.append(r)
T = pd.DataFrame(rows).set_index(["CNN", "prediction"])
pd.set_option("display.width", 250)
print("\n=== CNN alone (argmax) and in the ensemble with the notched covariance LightGBM ===")
print(T.round(3).to_string())
T.to_csv(ROOT / "experiments/exp012_lpft_adabn.csv")

best_name, best_mode = T.drop(index="scratch", level=0)["ens mean"].idxmax()
log(f"best pretrained variant: {best_name} / {best_mode} -> final models (3 seeds) for the test set")
p_te = np.zeros((len(Xte), 6))
for seed in range(3):
    mdl = fit_all(A, y, f"final seed {seed}", seed=seed)[best_name]
    p_te += (predict(mdl, A_te) if best_mode == "plain" else predict_adabn(mdl, A_te, fte)) / 3
np.savez(ROOT / "data/processed/oof/cnn_pretrained_best.npz", oof_session=OOF[(best_name, best_mode, "session")],
         oof_person=OOF[(best_name, best_mode, "person")], test=p_te, ref=ref, y=y, s=s,
         variant=f"{best_name} / {best_mode}")
TMP.unlink(missing_ok=True)
log("saved data/processed/oof/cnn_pretrained_best.npz")
