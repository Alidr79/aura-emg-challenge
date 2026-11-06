"""exp004: CNN (EMGNet) configuration sweep on MPS, scored on both CV schemes.

session CV -> all held-out sessions, and the "twin" subset (LB proxy)
person CV  -> people never seen in training (live-test proxy)

(An earlier partial run with the old 7-person-cluster folds showed session
scaling clearly helps: 0.535 vs 0.485 without, so that variant is dropped.)

Each config: 7 folds, trained on all window positions (stride 0.1 s), scored on
test-like windows (one per segment at rel_pos 0.6). Final-epoch models only.

Run: python -u experiments/exp004_cnn_sweep.py 2>&1 | tee logs/exp004.log   (tqdm bar per fold)
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data import load, make_train_windows
from src.folds import TWIN_SESSIONS, make_folds
from src.nn import AugCfg, TrainCfg, predict, prepare, session_scale, to_device, train_model

tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]; m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
A_raw = prepare(X)
A_ss = session_scale(A_raw, s, ref)
twin = np.isin(s, TWIN_SESSIONS)

base = TrainCfg(epochs=40)
configs = {
    "base (session-scaled)":        (A_ss, base),
    "wide + rot 0.5 + 60 ep":       (A_ss, replace(base, epochs=60, aug=AugCfg(rot_p=0.5), model_kw=dict(F=128, imu_F=48))),
    "+ band rotation p=0.5":        (A_ss, replace(base, aug=AugCfg(rot_p=0.5))),
    "wider F=128":                  (A_ss, replace(base, model_kw=dict(F=128, imu_F=48))),
    "60 epochs":                    (A_ss, replace(base, epochs=60)),
    "no label smoothing, wd=0.05":  (A_ss, replace(base, label_smoothing=0.0, wd=0.05)),
}

rows = []
for name, (A, cfg) in configs.items():
    res = {"config": name}
    for scheme in ("session", "person"):
        t0 = time.time()
        oof = np.zeros((len(m), 6))
        for k, (trn, va) in enumerate(make_folds(s, scheme)):
            model, _ = train_model(to_device(A[trn]), y[trn], cfg, progress=f"{name[:22]} | {scheme} fold {k}")
            vv = va[ref[va]]
            oof[vv] = predict(model, to_device(A[vv]), cfg.aug.crop)
        p = oof[ref].argmax(1)
        res[f"{scheme}_f1"] = f1_score(y[ref], p, average="macro")
        if scheme == "session":
            res["twin_f1"] = f1_score(y[ref & twin], oof[ref & twin].argmax(1), average="macro")
            out = Path(__file__).resolve().parents[1] / "data/processed/oof"; out.mkdir(parents=True, exist_ok=True)
            np.save(out / f"exp004_oof_{len(rows)}.npy", oof)
        res[f"{scheme}_sec"] = round(time.time() - t0)
    rows.append(res)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)

df = pd.DataFrame(rows).set_index("config")
print("\n", df.round(3).to_string())
df.to_csv(Path(__file__).with_suffix(".csv"))
