"""exp034: AuraNet+ members inside our pipeline (ensemble + protocol decoding + per-file self-training), per site.

Starting point, the LB 0.902 pipeline (exp022): ensemble C (12 members, equal weights) -> per-file self-training under
protocol counts (Hungarian only for files with more than 60 actions). exp031 showed that the public leaderboard sees
two 50 Hz files only; the 60 Hz files 3 and 5 (170 of the 230 private actions) are judged on CV alone. So the choice is
made per hardware site, from the file's own mains line (preprocess.mains_hz), never from an id:

  50 Hz recordings   candidates: C, C + each AuraNet+ member set              incumbent: C
  60 Hz recordings   candidates: C, the 7 feature models of C (exp031 hedge),
                     and both of them + each AuraNet+ member set              incumbent: the better of C / 7 features
Rule fixed before running (as exp024 / exp028): on the site's recordings, best mean of session and person CV with
self-training; within 0.002 the smaller set; it must beat the incumbent by more than 0.002, else the incumbent stays.

-> submissions/exp034_auranet.csv, experiments/exp034_*.csv

Run: python -I -u experiments/exp034_auranet_ensemble.py 2>&1 | tee logs/exp034.log
"""
import sys
import time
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

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)
pd.set_option("display.width", 250)
OOF, EXP = ROOT / "data/processed/oof", ROOT / "experiments"
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]
ST = dict(w=0.5, iters=3, C=0.2, dims=(10, 20))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

# ------------------------------------------------------------------ members
E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)
names = [str(n) for n in E["names"]]
C_NAMES = [str(n) for n in E["chosen"]]
FEAT = [n for n in C_NAMES if "CNN" not in n]
MEM = {n: {"session": E[f"oof_session_{names.index(n)}"], "person": E[f"oof_person_{names.index(n)}"],
           "test": E[f"test_{names.index(n)}"]} for n in names}
AUR = {"AuraNet+ scratch": "auranet_scratch_3seeds", "AuraNet+ frozen": "auranet_frozen_3seeds",
       "AuraNet+ LP-FT": "auranet_lpft_3seeds"}
first = np.load(OOF / "cnn_ea_scratch_3seeds.npz")
ref = first["ref"]
for n, f in AUR.items():
    z = np.load(OOF / f"{f}.npz")
    assert (z["ref"] == ref).all() and (z["y"] == first["y"]).all()
    MEM[n] = {"session": z["oof_session"][ref], "person": z["oof_person"][ref], "test": z["test"]}
SETS = {"scratch": ["AuraNet+ scratch"], "frozen": ["AuraNet+ frozen"], "LP-FT": ["AuraNet+ LP-FT"],
        "LP-FT + scratch": ["AuraNet+ LP-FT", "AuraNet+ scratch"], "all 3": list(AUR)}
CAND = {"50 Hz": {"C (LB 0.902)": C_NAMES} | {f"C + AuraNet+ {k}": C_NAMES + v for k, v in SETS.items()},
        "60 Hz": {"C (LB 0.902)": C_NAMES, "7 feature models (exp031 hedge)": FEAT}
                 | {f"C + AuraNet+ {k}": C_NAMES + v for k, v in SETS.items()}
                 | {f"7 features + AuraNet+ {k}": FEAT + v for k, v in SETS.items()}}

# ------------------------------------------------------------------ self-training views (as exp022)
tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
assert (ref == first["ref"]).all() and (y == first["y"]).all()
Xte, mte = make_test_windows(te)
fte = mte.file_id.values
Xm, Xtem = notch_mains_all(X), notch_mains_all(Xte)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fte, Cte = cached_extract(Xtem, "test_mains"), cached_covariances(Xtem, "test_mains")
M = reference(C)
Fn, Fn_te = session_normalize_ref(F, s, ref).to_numpy(), session_normalize_ref(Fte, fte + 100).to_numpy()
TG, TG_te = tangent_at(C, M), tangent_at(Cte, M)
TS, TS_te = tangent_features(C, s, ref), tangent_features(Cte, fte)
views = lambda fn, tg, ts: [ts, np.concatenate([fn, ts], 1), np.concatenate([fn, tg, ts], 1)]
V, V_te = [v[ref] for v in views(Fn, TG, TS)], views(Fn_te, TG_te, TS_te)
yr, sr = y[ref], s[ref]
sess = np.unique(sr)
SITE = {"50 Hz": ~np.isin(sr, SIXTY_HZ), "60 Hz": np.isin(sr, SIXTY_HZ)}
log(f"{len(yr)} evaluation windows in {len(sess)} recordings, {len(Xte)} test actions")


def self_trained(P, recs):
    def one(g):
        i = np.flatnonzero(sr == g)
        return i, adapt.self_train(P[i], [v[i] for v in V], **ST)
    z = np.full(len(yr), -1)
    for i, zz in Parallel(n_jobs=14)(delayed(one)(g) for g in recs):
        z[i] = zz
    return z


# ------------------------------------------------------------------ candidates, scored on each site's recordings
rows, Z = {}, {}
for site, cands in CAND.items():
    k = SITE[site]
    recs = np.unique(sr[k])
    for name, members in cands.items():
        r = {"members": len(members)}
        for sch in ("session", "person"):
            P = np.mean([MEM[n][sch] for n in members], 0)
            zh = adapt.decode_files(P, sr)
            zs = self_trained(P, recs)
            Z[(site, name, sch)] = zs
            r[f"{sch} Hung"] = mf1(yr[k], zh[k])
            r[f"{sch} self-trained"] = mf1(yr[k], zs[k])
        r["mean"] = (r["session self-trained"] + r["person self-trained"]) / 2
        rows[(site, name)] = r
    log(f"{site}: {len(cands)} candidates scored")
R = pd.DataFrame.from_dict(rows, orient="index")
print("\n=== candidates per site (macro F1 on that site's recordings; mean = session + person self-trained) ===")
print(R.round(3).to_string())

pick = {}
for site in CAND:
    r = R.loc[site]
    inc = "C (LB 0.902)" if site == "50 Hz" else r.loc[["C (LB 0.902)", "7 feature models (exp031 hedge)"], "mean"].idxmax()
    best = r["mean"].max()
    win = r[r["mean"] >= best - 0.002].sort_values(["members", "mean"], ascending=[True, False]).index[0]
    pick[site] = win if r.loc[win, "mean"] > r.loc[inc, "mean"] + 0.002 else inc
    log(f"{site}: incumbent {inc} ({r.loc[inc, 'mean']:.3f}) -> rule picks {pick[site]} ({r.loc[pick[site], 'mean']:.3f})")

# overall CV of the per-site pipeline, next to the LB 0.902 pipeline and the exp031 hedge
def combined(choice):
    out = {}
    for sch in ("session", "person"):
        z = np.where(SITE["60 Hz"], Z[("60 Hz", choice["60 Hz"], sch)], Z[("50 Hz", choice["50 Hz"], sch)])
        out[f"{sch} CV"] = mf1(yr, z)
    return out


PIPES = {"exp022: C everywhere (LB 0.902)": {"50 Hz": "C (LB 0.902)", "60 Hz": "C (LB 0.902)"},
         "exp031 hedge: C on 50 Hz, 7 feature models on 60 Hz": {"50 Hz": "C (LB 0.902)", "60 Hz": "7 feature models (exp031 hedge)"},
         "exp034: rule's pick per site": pick}
R2 = pd.DataFrame({k: combined(v) for k, v in PIPES.items()}).T
print("\n=== whole pipelines, all 28 recordings, with self-training ===")
print(R2.round(3).to_string())
pc = pd.DataFrame({(sch, k): f1_score(yr, np.where(SITE["60 Hz"], Z[("60 Hz", v["60 Hz"], sch)], Z[("50 Hz", v["50 Hz"], sch)]),
                                      average=None, labels=range(6))
                   for sch in ("session", "person") for k, v in PIPES.items()}, index=CLASSES)
print("\n=== per-class F1 ===")
print(pc.round(3).T.to_string())

# ------------------------------------------------------------------ test set
z_te = np.empty(len(Xte), int)
info = {}
for f in np.unique(fte):
    i = np.flatnonzero(fte == f)
    site = f"{mains_hz([Xte[j] for j in i])} Hz"
    P_te = np.mean([MEM[n]["test"][i] for n in CAND[site][pick[site]]], 0)
    one = len(i) <= 60
    z_te[i] = adapt.self_train(P_te, [v[i] for v in V_te], **ST) if one else adapt.assign(np.log(np.clip(P_te, 1e-9, None)))
    info[f] = {"actions": len(i), "mains": site, "members": pick[site],
               "decoding": "self-training" if one else "Hungarian only (more than one session)"}
sub = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[z_te]})
out = ROOT / "submissions/exp034_auranet.csv"
sub.to_csv(out, index=False)
prev = {k: pd.read_csv(ROOT / f"submissions/{k}.csv") for k in ("exp022_C_selftrain", "exp031_H_hedge_60hz_rule")}
assert all((d.action_id.values == mte.action_id.values).all() for d in prev.values())
info = pd.DataFrame(info).T
for k, d in prev.items():
    info[f"changed vs {k}"] = pd.Series(sub.gesture.values != d.gesture.values).groupby(fte).sum()
print("\n=== test files ===")
print(info.to_string())
print(pd.crosstab(fte, sub.gesture).reindex(columns=CLASSES, fill_value=0).to_string())
R.to_csv(EXP / "exp034_candidates.csv")
R2.to_csv(EXP / "exp034_pipelines.csv")
pc.to_csv(EXP / "exp034_per_class.csv")
info.to_csv(EXP / "exp034_test_files.csv")
log(f"saved {out.name}: {(sub.gesture.values != prev['exp022_C_selftrain'].gesture.values).sum()} of {len(sub)} actions "
    f"differ from the LB 0.902 file")
