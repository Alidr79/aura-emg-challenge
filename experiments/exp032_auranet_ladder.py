"""exp032: AuraNet (the host's baseline, pieeg/Aura_Net) in our cross-validation, then a ladder of changes.

The host published AuraNet's architecture and training code (MIT, no weights) and invited participants to change it.
S0 is AuraNet exactly as published, run in our two CV schemes: its causal filter, its per-channel robust scale per
recording, a 1 s window, its optimiser recipe (AdamW 1e-3, weight decay 1e-4, batch 64, constant LR, class-weighted
cross-entropy, 40 epochs; its early stopping is replaced by the fixed epoch count, as for all our CV runs).
Every later step changes ONE thing:

  S1  our training recipe        one-cycle LR 3e-3, weight decay 1e-2, batch 256, label smoothing, gain jitter + noise
  S2  our input                  50/60 Hz mains notch, zero-phase band-pass, 1.28 s with random time-shift crop
  S3  Euclidean alignment        per-recording whitening instead of per-channel scale (exp021)
  S4  global pooling             mean + max over time instead of flattening time positions
  S5  log-power                  log mean power of each spatial mixture (the deep form of our covariance features)
  S6  wider                      16 temporal filters x 4 mixtures instead of 8 x 2
  S7  IMU branch                 EMGNet's IMU branch (AuraNet reads EMG only)
  S8  pose head                  AuraNet's second head (optical hand pose, 8 DoF) trained jointly, train windows only
  S9  frame jitter               random small rotations of the 8-channel space (the band sits differently, nb10)

Rule fixed before running: S0-S2 always run in sequence (S2 is the base every later change needs). From S3 on, a step
is kept if it raises the mean of the four CV scores (session / person x argmax / protocol decoding) by more than
0.005 over the configuration it builds on; the next step builds on the last kept one.
2 seeds per step (probabilities averaged). Chosen configuration -> experiments/exp032_chosen.json (used by exp033).

Run: python -I -u experiments/exp032_auranet_ladder.py 2>&1 | tee logs/exp032.log
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import adapt
from src.auranet import AuraNetOriginal, AuraNetPlus, n_params, pose_targets, prepare_shipped, robust_scale
from src.data import ROOT, load, make_train_windows
from src.folds import make_folds
from src.nn import AugCfg, TrainCfg, euclidean_align, predict, prepare, to_device, train_model
from src.preprocess import notch_mains_all

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)
pd.set_option("display.width", 250)
OOF, EXP = ROOT / "data/processed/oof", ROOT / "experiments"
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]
SEEDS = (0, 1)
SHIPPED_RECIPE = TrainCfg(epochs=40, batch=64, lr=1e-3, wd=1e-4, label_smoothing=0.0, schedule="constant",
                          arch=AuraNetOriginal, aug=AugCfg(crop=250, amp_sigma=0.0, noise=0.0))
OUR_RECIPE = TrainCfg(epochs=40, arch=AuraNetOriginal, aug=AugCfg(crop=250))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

# ------------------------------------------------------------------ data: three input versions of the same windows
tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
yr, sr = y[ref], s[ref]
is60 = np.isin(sr, SIXTY_HZ)
Xm = prepare(notch_mains_all(X))
INPUT = {"shipped": to_device(robust_scale(prepare_shipped(X), s, ref)),
         "robust": to_device(robust_scale(Xm, s, ref)),
         "ea": to_device(euclidean_align(Xm, s, ref))}
POSE = to_device(pose_targets(tr, m))
log(f"{len(y)} windows, {ref.sum()} evaluation windows; pose targets on {np.isfinite(POSE[:, 0].cpu().numpy()).mean():.0%} of windows")


def run(step):
    """OOF probabilities (ref windows) of one configuration, both CV schemes, averaged over SEEDS."""
    A, cfg, crop = INPUT[step["input"]], step["cfg"], step["crop"]
    P = {sch: np.zeros((len(y), 6)) for sch in ("session", "person")}
    sec = []
    for seed in SEEDS:
        for sch in ("session", "person"):
            for trn, va in make_folds(s, sch):
                vv = va[ref[va]]
                t0 = time.time()
                mdl, _ = train_model(A[trn], y[trn], replace(cfg, seed=seed), aux=POSE[trn] if step["aux"] else None)
                sec.append(time.time() - t0)
                P[sch][vv] += predict(mdl, A[vv], crop) / len(SEEDS)
    return {sch: p[ref] for sch, p in P.items()}, float(np.mean(sec)), n_params(mdl)


def scores(P):
    out = {}
    for sch in ("session", "person"):
        z = adapt.decode_files(P[sch], sr)
        out[f"{sch[:4]} argmax"] = mf1(yr, P[sch].argmax(1))
        out[f"{sch[:4]} Hung"] = mf1(yr, z)
        out[f"{sch[:4]} Hung 50 Hz"] = mf1(yr[~is60], z[~is60])
        out[f"{sch[:4]} Hung 60 Hz"] = mf1(yr[is60], z[is60])
    out["mean"] = np.mean([out[k] for k in ("sess argmax", "sess Hung", "pers argmax", "pers Hung")])
    return out


def plus(base, kw=None, aug=None, **over):
    """A copy of configuration `base` with model / augmentation settings updated."""
    cfg = base["cfg"]
    cfg = replace(cfg, model_kw={**cfg.model_kw, **(kw or {})}, aug=replace(cfg.aug, **(aug or {})))
    return {**base, "cfg": cfg, **over}


S2_BASE = dict(input="robust", cfg=TrainCfg(epochs=40, arch=AuraNetPlus), crop=288, aux=False)
LADDER = [
    ("S0", "AuraNet as published (its filter, scale, 1 s window, recipe)", lambda b: dict(input="shipped", cfg=SHIPPED_RECIPE, crop=250, aux=False)),
    ("S1", "+ our training recipe", lambda b: dict(input="shipped", cfg=OUR_RECIPE, crop=250, aux=False)),
    ("S2", "+ our input (50/60 Hz notch, zero-phase, 1.28 s, time-shift crop)", lambda b: S2_BASE),
    ("S3", "+ Euclidean alignment instead of per-channel scale", lambda b: plus(b, input="ea")),
    ("S4", "+ global pooling over time (mean + max)", lambda b: plus(b, kw=dict(pool="global"))),
    ("S5", "+ log-power of every spatial mixture", lambda b: plus(b, kw=dict(logpower=True))),
    ("S6", "+ wider: 16 temporal filters x 4 mixtures", lambda b: plus(b, kw=dict(F1=16, D=4))),
    ("S7", "+ IMU branch", lambda b: plus(b, kw=dict(imu=True))),
    ("S8", "+ pose head trained jointly (8 DoF, train only)", lambda b: plus(b, kw=dict(n_pose=8), aux=True)),
    ("S9", "+ frame jitter (random small rotations of the channels)", lambda b: plus(b, aug=dict(frame_sigma=0.1))),
]

rows, probs, best, best_mean = {}, {}, None, -1.0
for sid, desc, make in LADDER:
    step = make(best)
    P, sec, npar = run(step)
    sc = scores(P)
    keep = sid in ("S0", "S1", "S2") or sc["mean"] > best_mean + 0.005
    if keep and sid != "S0":
        best, best_mean = step, sc["mean"]
    rows[f"{sid} {desc}"] = {**sc, "kept": keep, "params": npar, "sec/model": sec}
    probs[sid] = P
    log(f"{sid} {desc}: sess {sc['sess argmax']:.3f}/{sc['sess Hung']:.3f}  pers {sc['pers argmax']:.3f}/{sc['pers Hung']:.3f}  "
        f"mean {sc['mean']:.3f}  60 Hz {sc['sess Hung 60 Hz']:.3f}/{sc['pers Hung 60 Hz']:.3f}  -> {'kept' if keep else 'dropped'}  "
        f"({npar:,} params, {sec:.0f} s/model)")

R = pd.DataFrame.from_dict(rows, orient="index")
print("\n=== AuraNet ladder: macro F1, 2 seeds, argmax / protocol decoding (Hung), per site with decoding ===")
print(R.drop(columns=["params", "sec/model"]).round(3).to_string())
R.to_csv(EXP / "exp032_auranet_ladder.csv")
np.savez_compressed(OOF / "auranet_ladder_exp032.npz", steps=np.array(list(probs)), y=yr, s=sr,
                    **{f"{k}_{sch}": v[sch] for k, v in probs.items() for sch in ("session", "person")})
chosen = {"input": best["input"], "model_kw": best["cfg"].model_kw, "aug": vars(best["cfg"].aug), "aux": best["aux"],
          "crop": best["crop"], "cv_mean": best_mean}
(EXP / "exp032_chosen.json").write_text(json.dumps(chosen, indent=2))
log(f"chosen configuration: {chosen}")
