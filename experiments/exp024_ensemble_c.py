"""exp024: ensemble C — ensemble B with the Euclidean-aligned CNN members of exp023.

Candidates (equal weights, as always since exp017):
  B                         the 9 members of exp018 (LB 0.888)
  B, CNNs -> EA CNNs        frozen and LP-FT CNN replaced by their aligned versions
  B + EA scratch            the aligned scratch CNN added
  B, CNNs -> EA + scratch   both changes
  B + all 3 EA CNNs         old and new CNNs side by side
Rule fixed before looking: the candidate with the highest mean of the four CV scores wins
(ties within 0.002 -> fewer members). Its members are stored in ensemble_exp024.npz ("chosen").

Run: python -I -u experiments/exp024_ensemble_c.py 2>&1 | tee logs/exp024.log
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.adapt import assign
from src.data import CLASSES, ROOT, load, make_test_windows

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF = ROOT / "data/processed/oof"
B_NAMES = ["LGBM covariance", "CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)", "ExtraTrees", "SVM", "kNN", "MLP",
           "ET covariance", "SVM covariance"]
EA = {"EA CNN frozen (3 seeds)": "cnn_ea_frozen_3seeds", "EA CNN LP-FT (3 seeds)": "cnn_ea_lpft_3seeds",
      "EA CNN scratch (3 seeds)": "cnn_ea_scratch_3seeds"}

E = np.load(OOF / "ensemble_exp018.npz", allow_pickle=True)
names18 = [str(n) for n in E["names"]]
first = np.load(OOF / f"{next(iter(EA.values()))}.npz")
ref, y, s = first["ref"], first["y"], first["s"]
yr, sr = y[ref], s[ref]
MEM = {n: {"session": E[f"oof_session_{names18.index(n)}"], "person": E[f"oof_person_{names18.index(n)}"],
           "test": E[f"test_{names18.index(n)}"]} for n in B_NAMES}
for n, f in EA.items():
    z = np.load(OOF / f"{f}.npz")
    assert (z["ref"] == ref).all() and (z["y"] == y).all()
    MEM[n] = {"session": z["oof_session"][ref], "person": z["oof_person"][ref], "test": z["test"]}
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))


def hungarian(p, groups):
    out = np.empty(len(p), int)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        out[i] = assign(np.log(np.clip(p[i], 1e-9, None)))
    return out


def score(members):
    out = []
    for sch in ("session", "person"):
        p = np.mean([MEM[n][sch] for n in members], 0)
        out += [mf1(yr, p.argmax(1)), mf1(yr, hungarian(p, sr))]
    return out


swap = lambda: [{"CNN frozen (3 seeds)": "EA CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)": "EA CNN LP-FT (3 seeds)"}.get(n, n)
                for n in B_NAMES]
CANDIDATES = {
    "B (exp018, LB 0.888)": B_NAMES,
    "B, CNNs -> EA CNNs": swap(),
    "B + EA scratch": B_NAMES + ["EA CNN scratch (3 seeds)"],
    "B, CNNs -> EA CNNs + EA scratch": swap() + ["EA CNN scratch (3 seeds)"],
    "B + all 3 EA CNNs": B_NAMES + list(EA),
}
rows = {f"alone: {n}": score([n]) for n in list(EA) + ["CNN frozen (3 seeds)", "CNN LP-FT (3 seeds)"]}
rows.update({k: score(v) for k, v in CANDIDATES.items()})
R = pd.DataFrame(rows, index=["sess argmax", "sess Hung", "pers argmax", "pers Hung"]).T
R["mean"] = R.mean(axis=1)
print("=== aligned CNN members and ensemble candidates (equal weights) ===")
print(R.round(3).to_string())
R.to_csv(ROOT / "experiments/exp024_ensemble_c.csv")

cand = R.loc[list(CANDIDATES)].copy()
cand["n"] = [len(CANDIDATES[k]) for k in cand.index]
best = cand["mean"].max()
chosen_name = cand[cand["mean"] >= best - 0.002].sort_values(["n", "mean"], ascending=[True, False]).index[0]
chosen = CANDIDATES[chosen_name]
log(f"chosen: {chosen_name} ({len(chosen)} members, mean {cand.loc[chosen_name, 'mean']:.3f})")

names = list(MEM)
np.savez(OOF / "ensemble_exp024.npz", names=np.array(names), chosen=np.array(chosen),
         **{f"test_{i}": MEM[n]["test"] for i, n in enumerate(names)},
         **{f"oof_session_{i}": MEM[n]["session"] for i, n in enumerate(names)},
         **{f"oof_person_{i}": MEM[n]["person"] for i, n in enumerate(names)})
te = load("test")
_, mte = make_test_windows(te)
fte = mte.file_id.values
p_te = np.mean([MEM[n]["test"] for n in chosen], 0)
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[hungarian(p_te, fte)]})
sub.to_csv(ROOT / "submissions/exp024_ensemble_C.csv", index=False)
subB = pd.read_csv(ROOT / "submissions/exp018_ensemble_B.csv")
log(f"saved exp024_ensemble_C.csv (Hungarian only): agreement with B {(sub.gesture.values == subB.gesture.values).mean():.1%}")
