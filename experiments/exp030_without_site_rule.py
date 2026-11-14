"""exp030: pipeline F without the 60 Hz member rule.

Leaderboard feedback (2026-11-14): exp028_frames_cnn.csv (pipeline F) scored 0.858 and exp027_E_frames.csv
0.847, against 0.902 for C + self-training. 17 of F's 21 changed actions are in the two 60 Hz files and come
from one rule: "on 60 Hz files use only the 7 feature models". That rule rested on 7 recordings of 4 people
(nb10 §8) and was flagged as the least certain part. It is withdrawn here:

  pipeline G   50 Hz file: 12 members of C + 4 aligned members + aligned scratch CNN   (as F)
               60 Hz file: the 12 members of C, no alignment                           (as the LB 0.902 file)

Nothing is retrained: all probabilities come from exp024 / exp027 / exp028.

Run: python -I -u experiments/exp030_without_site_rule.py 2>&1 | tee logs/exp030.log
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src import adapt
from src.data import CLASSES, ROOT, load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.preprocess import mains_hz, notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features

pd.set_option("display.width", 250)
OOF = ROOT / "data/processed/oof"
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]
ST = dict(w=0.5, iters=3, C=0.2, dims=(10, 20))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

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
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fn = session_normalize_ref(F, s, ref).to_numpy()
TG, TS = tangent_at(C, reference(C)), tangent_features(C, s, ref)
V = [v[ref] for v in (TS, np.concatenate([Fn, TS], 1), np.concatenate([Fn, TG, TS], 1))]
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
Fn_te = session_normalize_ref(Fte, fte + 100).to_numpy()
TG_te, TS_te = tangent_at(Cte, reference(C)), tangent_features(Cte, fte)
V_te = [TS_te, np.concatenate([Fn_te, TS_te], 1), np.concatenate([Fn_te, TG_te, TS_te], 1)]
yr, sr = y[ref], s[ref]
sess = np.unique(s)
is60 = np.isin(sr, SIXTY_HZ)

E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)
K = np.load(OOF / "canonical_exp027.npz", allow_pickle=True)
N = np.load(OOF / "cnn_canonical_exp028.npz", allow_pickle=True)
names, chosen = [str(n) for n in E["names"]], [str(n) for n in E["chosen"]]
FEAT = [n for n in chosen if "CNN" not in n]
SCRATCH = [str(n) for n in N["names"]].index("scratch")
mem = lambda key, ns: [E[f"{key}_{names.index(n)}"] for n in ns]
aligned = lambda key: mem(key, chosen) + [K[f"{key}_{j}"] for j in range(len(K["names"]))] + [N[f"{key}_{SCRATCH}"]]


def self_trained(P):
    z = np.empty(len(yr), int)
    for zz, idx in Parallel(n_jobs=14)(delayed(lambda g: (adapt.self_train(P[sr == g], [v[sr == g] for v in V], **ST), np.flatnonzero(sr == g)))(g) for g in sess):
        z[idx] = zz
    return z


# ------------------------------------------------------------------ nested-CV numbers (same out-of-fold probabilities as exp027/028)
rows = {}
for name, on60 in (("C + self-training (LB 0.902)", None), ("F: 60 Hz -> 7 feature models (LB 0.858)", FEAT), ("G: 60 Hz -> the 12 members of C", chosen)):
    r = {}
    for sch in ("session", "person"):
        key = f"oof_{sch}"
        P = np.mean(mem(key, chosen), 0) if on60 is None else np.where(is60[:, None], np.mean(mem(key, on60), 0), np.mean(aligned(key), 0))
        z = self_trained(P)
        r[f"{sch} CV"], r[f"{sch} 50 Hz"], r[f"{sch} 60 Hz"] = mf1(yr, z), mf1(yr[~is60], z[~is60]), mf1(yr[is60], z[is60])
    rows[name] = r
R = pd.DataFrame(rows).T
print("=== nested CV with self-training ===")
print(R.round(3).to_string())

# ------------------------------------------------------------------ test set
aligned_files = set(int(f) for f in N["aligned_files"])
z_te = np.empty(len(Xte), int)
for f in np.unique(fte):
    i = np.flatnonzero(fte == f)
    use = mains_hz([Xte[j] for j in i]) == 50 and int(f) in aligned_files
    P = np.mean([p[i] for p in (aligned("test") if use else mem("test", chosen))], 0)
    z_te[i] = adapt.self_train(P, [v[i] for v in V_te], **ST) if len(i) <= 60 else adapt.assign(np.log(np.clip(P, 1e-9, None)))
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[z_te]})
ref_sub = {k: pd.read_csv(ROOT / f"submissions/{k}.csv").gesture.values for k in ("exp022_C_selftrain", "exp028_frames_cnn")}
chg = pd.DataFrame({f"vs {k}": pd.Series(sub.gesture.values != v).groupby(fte).sum() for k, v in ref_sub.items()})
print("\n=== test set: actions changed per file ===")
print(chg.to_string())
assert (sub.gesture.values[np.isin(fte, [3, 5])] == ref_sub["exp022_C_selftrain"][np.isin(fte, [3, 5])]).all(), "60 Hz files must equal the LB 0.902 file"
assert (sub.gesture.values[~np.isin(fte, [3, 5])] == ref_sub["exp028_frames_cnn"][~np.isin(fte, [3, 5])]).all(), "50 Hz files must equal pipeline F"
out = ROOT / "submissions/exp030_G_frames_no_site_rule.csv"
sub.to_csv(out, index=False)
print(f"\nsaved {out.name}: {(sub.gesture.values != ref_sub['exp022_C_selftrain']).sum()} of {len(sub)} actions differ from the LB 0.902 file")
R.to_csv(ROOT / "experiments/exp030_without_site_rule.csv")
