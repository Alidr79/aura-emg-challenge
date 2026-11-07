"""exp009: stress tests. Which recipe survives the ways the test set may differ from our CV?

nb05 (covariance tangent features) won CV by +0.09 but lost 0.06 on the LB. A simulation from
our own session-CV predictions puts that outcome at p ~ 0.003, so the test differs from our CV
in some way that hurts nb05. Each stress test re-creates one suspected difference inside CV
(scored only on held-out TRAIN sessions) and we look for the recipe that stays good under all:

  clean        per-session normalisation, eval windows at rel_pos 0.6 (= our usual CV)
  merged       two held-out recordings normalised TOGETHER as one "file"
               (test file 3 has 110 actions, about two sessions)
  pos 0.0/0.3/0.9
               eval windows at another position inside each segment (the true test
               position is uncertain: adversarial validation says 0.5-0.8)
  mains-out    (scheme) all 60 Hz recordings held out together: an unseen mains environment

Recipes: nb04-like (session z-scored hand-crafted features), nb05 (+ global + re-centred
tangent), single views, and the same after the 50+60 Hz mains notch (marked ').

Run: python -u experiments/exp009_stress_tests.py 2>&1 | tee logs/exp009.log
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.cv import LGB_PARAMS, balanced_weights
from src.data import ROOT, load, make_train_windows
from src.features import cached_extract, session_normalize_ref
from src.folds import make_folds
from src.preprocess import notch_mains_all
from src.riemann import cached_covariances, reference, tangent_at, tangent_features, tangent_frame

pd.set_option("display.width", 220)
T0 = time.time()
SIXTY_HZ = [10, 11, 15, 16, 22, 23, 24]   # train sessions with 60 Hz mains (exp008)

tr = load("train")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values


def eval_windows(p):
    """One window per segment: the one closest to relative position p (0 = onset, 1 = end)."""
    w = np.zeros(len(m), bool)
    w[m.assign(d=(m.rel_pos - p).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
    return w


ref = eval_windows(0.6)
POS = [0.0, 0.3, 0.9]
EVAL = {p: eval_windows(p) for p in POS}

print("features (raw + mains-notched) ...", flush=True)
Xm = notch_mains_all(X)
RAW = {"": (cached_extract(X, "train_ok_s01"), cached_covariances(X, "train_ok_s01")),
       "'": (cached_extract(Xm, "train_ok_s01_mains"), cached_covariances(Xm, "train_ok_s01_mains"))}
TGLOB = {k: tangent_at(C, reference(C)) for k, (F, C) in RAW.items()}
print(f"  done in {time.time() - T0:.0f} s", flush=True)


def build(recipe, idx, groups, refmask=None):
    """Features of windows idx; Fn / TS normalised within `groups` using the refmask windows."""
    parts = []
    for b in recipe:
        tag = "'" if b.endswith("'") else ""
        F, C = RAW[tag]
        k, pre = b.rstrip("'"), ("m_" if tag else "")
        if k == "Fn":
            parts.append(session_normalize_ref(F.iloc[idx].reset_index(drop=True), groups, refmask).add_prefix(pre))
        elif k == "TG":
            parts.append(tangent_frame(TGLOB[tag][idx], pre + "rg_"))
        elif k == "TS":
            parts.append(tangent_frame(tangent_features(C[idx], groups, refmask), pre + "rt_"))
    return pd.concat(parts, axis=1)


def conditions(V, k):
    """Held-out sessions V of fold k -> {condition: (window idx, normalisation/decoding group)}."""
    inV = np.isin(s, V)
    idx = np.flatnonzero(ref & inV)
    out = {"clean": (idx, s[idx])}
    Vs = np.random.default_rng(k).permutation(V)
    pair = {g: i // 2 for i, g in enumerate(Vs)}
    if len(Vs) % 2 and len(Vs) > 1:
        pair[Vs[-1]] = (len(Vs) - 2) // 2          # odd count: the last one joins the previous pair
    out["merged"] = (idx, np.array([10_000 + 100 * k + pair[g] for g in s[idx]]))
    for p in POS:
        j = np.flatnonzero(EVAL[p] & inV)
        out[f"pos {p}"] = (j, s[j])
    return out


P = {**LGB_PARAMS, "n_estimators": 150}
W_ALL = balanced_weights(y)


def fit_predict(Dtr, ytr, wtr, Dvals):
    clf = lgb.LGBMClassifier(**P, n_jobs=1).fit(Dtr, ytr, sample_weight=wtr)
    return [clf.predict_proba(D[Dtr.columns]) for D in Dvals]


def hungarian(p, groups):
    out = p.argmax(1)
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        n = len(i)
        k = math.ceil(n / 10)
        sl = np.repeat(np.arange(6), [n - 5 * k] + [k] * 5)
        r, c = linear_sum_assignment(-np.log(np.clip(p[i], 1e-9, None))[:, sl])
        out[i[r]] = sl[c]
    return out


RECIPES = {
    "nb04-like: Fn": ["Fn"],
    "nb05: Fn+TG+TS": ["Fn", "TG", "TS"],
    "Fn+TS": ["Fn", "TS"],
    "Fn+TG": ["Fn", "TG"],
    "notched: Fn'": ["Fn'"],
    "notched: Fn'+TG'+TS'": ["Fn'", "TG'", "TS'"],
    "notched: Fn'+TS'": ["Fn'", "TS'"],
}
FOLDS = {"session": make_folds(s, "session"), "person": make_folds(s, "person"),
         "mains-out": [(np.flatnonzero(~np.isin(s, SIXTY_HZ)), np.flatnonzero(np.isin(s, SIXTY_HZ)))]}

rows = []
bar = tqdm(total=len(RECIPES) * len(FOLDS), desc="recipe x scheme")
for rname, recipe in RECIPES.items():
    D_all = build(recipe, np.arange(len(y)), s, ref)
    for sch, folds in FOLDS.items():
        jobs = []
        for k, (trn, va) in enumerate(folds):
            conds = conditions(np.unique(s[va]), k)
            jobs.append((trn, conds, [build(recipe, i, g) for i, g in conds.values()]))
        outs = Parallel(n_jobs=7, prefer="threads")(
            delayed(fit_predict)(D_all.iloc[trn], y[trn], W_ALL[trn], Dv) for trn, _, Dv in jobs)
        acc = {}
        for (_, conds, _), preds in zip(jobs, outs):
            for (cname, (i, g)), p in zip(conds.items(), preds):
                a = acc.setdefault(cname, [[], [], [], []])
                a[0].append(y[i]); a[1].append(g); a[2].append(p); a[3].append(s[i])
        for cname, (yy, gg, pp, ss) in acc.items():
            yy, gg, pp, ss = map(np.concatenate, (yy, gg, pp, ss))
            hu = hungarian(pp, gg)
            rows.append(dict(recipe=rname, scheme=sch, cond=cname,
                             argmax=f1_score(yy, pp.argmax(1), average="macro", labels=range(6)),
                             hungarian=f1_score(yy, hu, average="macro", labels=range(6))))
            if sch == "person" and cname == "clean":     # same sessions as mains-out, for comparison
                j = np.isin(ss, SIXTY_HZ)
                rows.append(dict(recipe=rname, scheme="person (60 Hz sessions only)", cond="clean",
                                 argmax=f1_score(yy[j], pp[j].argmax(1), average="macro", labels=range(6)),
                                 hungarian=f1_score(yy[j], hu[j], average="macro", labels=range(6))))
        bar.update(1)
        bar.set_postfix_str(f"{rname} | {sch} | {time.time() - T0:.0f} s")
        print(f"  {rname:24s} {sch:9s} " + " ".join(f"{r['cond']}={r['hungarian']:.3f}" for r in rows
                                                     if r["recipe"] == rname and r["scheme"] == sch), flush=True)
bar.close()

R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments/exp009_stress_tests.csv", index=False)
order = list(RECIPES)
for metric in ("hungarian", "argmax"):
    print(f"\n=== macro-F1 ({metric}) ===")
    for sch in ("session", "person"):
        t = R[R.scheme == sch].pivot(index="recipe", columns="cond", values=metric).loc[order]
        t = t[["clean", "merged", "pos 0.0", "pos 0.3", "pos 0.9"]]
        t["worst drop"] = t.drop(columns="clean").min(axis=1) - t["clean"]
        print(f"-- {sch} CV --")
        print(t.round(3).to_string())
    t = R[R.scheme.isin(["mains-out", "person (60 Hz sessions only)"]) & (R.cond == "clean")] \
        .pivot(index="recipe", columns="scheme", values=metric).loc[order]
    print("-- 60 Hz sessions: other 60 Hz people in training (person CV) vs NO 60 Hz data in training (mains-out) --")
    print(t.round(3).to_string())
print(f"\ntotal {time.time() - T0:.0f} s")
