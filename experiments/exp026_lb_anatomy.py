"""exp026: LB anatomy — what does the public score (0.902) say about brand-new users?

The public LB of C + self-training (0.902) sits ~0.11 above its session CV (0.791) and ~0.21 above its
person CV (0.693). Before chasing the LB further, split that gap up. Everything here uses train-CV
predictions plus two LABEL-FREE facts about the test set that we already had:
  * exp003: a session-identification classifier (trained on train sessions only) matched each test file
    to the train session it resembles most (file -> session, share of its windows):
    1 -> 25 (0.90), 2 -> 28 (0.88), 3 -> 23 (0.60), 4 -> 25 (0.60), 5 -> 16 (0.95)
  * exp006: 60 of test file 3's 110 actions are exact slices of train session 23 (detection only; their
    labels are never looked at or used).

1. Per-session macro F1 under session CV (the person has another session in train) and person CV (new
   person), for C + Hungarian and C + self-training; per-class F1 for new people.
2. LB minus session CV over all our submissions: a stable offset, or did it grow with the model zoo?
3. Who is in the test: simulate the LB from the session-CV predictions of exactly the people the test
   files were matched to (random 30% public split), with and without the session-23 overlap.
4. Overlap bound: assume every overlapping action is predicted perfectly (full memorisation), compare
   with the honest session-CV predictions for session 23 -> largest possible public-LB inflation.
5. Live proxies for new users (person CV): per window (no batch step) / Hungarian / self-training.

Run: python -I -u experiments/exp026_lb_anatomy.py 2>&1 | tee logs/exp026.log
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
from tqdm.auto import tqdm

from src import adapt
from src.data import CLASSES, ROOT, load, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import SESSION_CLUSTERS, person_of
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features

T0 = time.time()
log = lambda msg: print(f"[{time.time() - T0:5.0f} s] {msg}", flush=True)
pd.set_option("display.width", 220)
OOF = ROOT / "data/processed/oof"
ST = dict(w=0.5, iters=3, C=0.2, dims=(10, 20))                 # exp022 settings, unchanged
TEST_FILES = {1: (25, 60), 2: (28, 58), 3: (23, 110), 4: (25, 60), 5: (16, 60)}   # exp003 match, n actions
N_OVERLAP = 60                                                   # exp006: file 3 actions that are slices of session 23
LB_HISTORY = [  # (submission, session CV of the submitted pipeline, public LB)
    ("nb03 LGBM + CNN, argmax", 0.617, 0.709),
    ("nb04 + Hungarian", 0.624, 0.744),
    ("nb05 covariances (mains bug)", 0.715, 0.682),
    ("nb06 notched", 0.726, 0.777),
    ("nb07 pretrained CNN", 0.729, 0.783),
    ("nb08 ensemble B", 0.774, 0.888),
    ("nb09 C + self-training", 0.791, 0.902),
]
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))

# ------------------------------------------------------------------ data + ensemble C probabilities (as in exp022)
tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
Xm = notch_mains_all(X)
F, C = cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains")
Fn = session_normalize_ref(F, s, ref).to_numpy()
TG, TS = tangent_at(C, reference(C)), tangent_features(C, s, ref)
V = [v[ref] for v in (TS, np.concatenate([Fn, TS], 1), np.concatenate([Fn, TG, TS], 1))]
E = np.load(OOF / "ensemble_exp024.npz", allow_pickle=True)
names, chosen = [str(n) for n in E["names"]], [str(n) for n in E["chosen"]]
P = {sch: np.mean([E[f"oof_{sch}_{names.index(n)}"] for n in chosen], 0) for sch in ("session", "person")}
yr, sr = y[ref], s[ref]
log(f"{ref.sum()} evaluation windows in {len(np.unique(sr))} sessions, ensemble C = {len(chosen)} members")

# ------------------------------------------------------------------ 1. decode every session, both CV schemes
def decode(sch, g):
    i = np.flatnonzero(sr == g)
    p = P[sch][i]
    return sch, i, p.argmax(1), adapt.assign(np.log(np.clip(p, 1e-9, None))), adapt.self_train(p, [v[i] for v in V], **ST)


tasks = [(sch, g) for sch in ("session", "person") for g in np.unique(sr)]
pred = {(sch, k): np.empty(len(yr), int) for sch in ("session", "person") for k in ("argmax", "hung", "st")}
for sch, i, za, zh, zs in Parallel(n_jobs=14)(delayed(decode)(*t) for t in tqdm(tasks, desc="decode sessions", mininterval=2)):
    pred[(sch, "argmax")][i], pred[(sch, "hung")][i], pred[(sch, "st")][i] = za, zh, zs
log("decoded all sessions (argmax / Hungarian / self-training) under session and person CV")

rows = []
for g in np.unique(sr):
    i = sr == g
    rows.append(dict(session=g, person=person_of(g), n=int(i.sum()), has_twin=any(g in c for c in SESSION_CLUSTERS),
                     **{f"{sch[:4]} {k}": mf1(yr[i], pred[(sch, k)][i]) for sch in ("session", "person")
                        for k in ("hung", "st")}))
S = pd.DataFrame(rows).set_index("session")
S["new-person drop"] = S["sess st"] - S["pers st"]
print("\n=== 1. per-session macro F1 (C; session CV = person seen in train, person CV = new person) ===")
print(S.round(3).to_string())
summ = pd.DataFrame({f"{sch} CV": {k: mf1(yr, pred[(sch, k)]) for k in ("argmax", "hung", "st")}
                     for sch in ("session", "person")})
summ.index = ["per window (argmax, no batch step)", "Hungarian (batch: protocol counts)", "Hungarian + self-training"]
print("\n=== pooled macro F1 ===")
print(summ.round(3).to_string())
pc = pd.DataFrame({f"{sch} CV": f1_score(yr, pred[(sch, "st")], average=None, labels=range(6))
                   for sch in ("session", "person")}, index=CLASSES)
print("\n=== per-class F1, C + self-training ===")
print(pc.round(3).T.to_string())
print(f"\nsessions whose new-person F1 drops more than 0.2: "
      f"{S.index[S['new-person drop'] > 0.2].tolist()} (median drop {S['new-person drop'].median():.3f})")

# ------------------------------------------------------------------ 2. LB vs CV history
H = pd.DataFrame(LB_HISTORY, columns=["submission", "session CV", "public LB"]).set_index("submission")
H["LB - CV"] = H["public LB"] - H["session CV"]
ok_h = ~H.index.str.contains("mains bug")
print("\n=== 2. public LB minus session CV, every submission ===")
print(H.round(3).to_string())
print(f"offset without the mains-bug submission: mean {H['LB - CV'][ok_h].mean():+.3f}, sd {H['LB - CV'][ok_h].std():.3f} "
      f"(public-LB noise alone: sd ~0.03-0.04, exp005)")

# ------------------------------------------------------------------ 3 + 4. simulate the public LB from CV predictions
cluster_of = {g: next((c for c in SESSION_CLUSTERS if g in c), [g]) for g in np.unique(sr)}
idx_person = {f: np.flatnonzero(np.isin(sr, cluster_of[g])) for f, (g, _) in TEST_FILES.items()}
i23 = np.flatnonzero(sr == 23)
matched = set().union(*[cluster_of[g] for g, _ in TEST_FILES.values()])
i_other = np.flatnonzero(~np.isin(sr, list(matched)))
y_sess_st, y_sess_h = pred[("session", "st")], pred[("session", "hung")]


def simulate(rng, people: bool):
    """One pseudo test set (348 actions in 5 files) built from session-CV predictions, public = random 30%.
    people=True: each file is drawn from the person the test file was matched to; False: from anyone."""
    yt, yh, yo = [], [], []
    for f, (g, n) in TEST_FILES.items():
        if f == 3:     # 60 overlap actions (session 23, Hungarian only in the test) + 50 from someone not in the test
            k = rng.choice(i23, N_OVERLAP, replace=True)
            r = rng.choice(i_other if people else np.arange(len(yr)), n - N_OVERLAP, replace=True)
            yt += [yr[k], yr[r]]
            yh += [y_sess_h[k], y_sess_h[r]]
            yo += [yr[k], y_sess_h[r]]                           # overlap: perfect memorisation of session 23
        else:
            pool = idx_person[f] if people else np.arange(len(yr))
            k = rng.choice(pool, n, replace=True)
            yt.append(yr[k]), yh.append(y_sess_st[k]), yo.append(y_sess_st[k])
    yt, yh, yo = map(np.concatenate, (yt, yh, yo))
    pub = rng.permutation(len(yt)) < round(0.3 * len(yt))
    return mf1(yt[pub], yh[pub]), mf1(yt[pub], yo[pub]), mf1(yt[~pub], yh[~pub]), mf1(yt[~pub], yo[~pub])


rng = np.random.default_rng(0)
out = {}
for people in (True, False):
    sims = np.array([simulate(rng, people) for _ in tqdm(range(4000), desc=f"LB simulation (matched people={people})",
                                                           mininterval=2)])
    key = "test files drawn from their matched people" if people else "test files drawn from anyone (session CV)"
    out[(key, "public, honest")] = sims[:, 0]
    out[(key, "public, + overlap (perfect)")] = sims[:, 1]
    out[(key, "overlap gain, public")] = sims[:, 1] - sims[:, 0]
    out[(key, "overlap gain, private")] = sims[:, 3] - sims[:, 2]
L = pd.DataFrame({k: dict(mean=v.mean(), p5=np.percentile(v, 5), p95=np.percentile(v, 95), sd=v.std())
                  for k, v in out.items()}).T
print("\n=== 3 + 4. simulated LB of C + self-training (4000 pseudo test sets each) vs the real public LB 0.902 ===")
print(L.round(3).to_string())
for k in ("test files drawn from their matched people", "test files drawn from anyone (session CV)"):
    v = out[(k, "public, + overlap (perfect)")]
    log(f"{k}: P(simulated public >= 0.902) = {(v >= 0.902).mean():.3f}")
log(f"session 23 under session CV: accuracy {np.mean(y_sess_h[i23] == yr[i23]):.3f}, macro F1 {mf1(yr[i23], y_sess_h[i23]):.3f} "
    f"(its twin, session 11, is in training); person CV: {mf1(yr[i23], pred[('person', 'hung')][i23]):.3f}")
mp = {f: mf1(yr[idx_person[f]], y_sess_st[idx_person[f]]) for f in TEST_FILES}
log("session-CV macro F1 of the matched people: " + ", ".join(f"file {f} -> {mp[f]:.3f}" for f in mp)
    + f"; everyone: {mf1(yr, y_sess_st):.3f}")

# ------------------------------------------------------------------ save
pd.concat({"per session": S}, axis=0).to_csv(ROOT / "experiments/exp026_per_session.csv")
pd.concat({"pooled": summ, "per class": pc.T}, axis=0).to_csv(ROOT / "experiments/exp026_live_proxies.csv")
H.to_csv(ROOT / "experiments/exp026_lb_history.csv")
L.to_csv(ROOT / "experiments/exp026_lb_simulation.csv")
log("done")
