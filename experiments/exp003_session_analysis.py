"""exp003: why is the public LB (0.715) higher than test-like CV (0.575)?

H1  Session quality varies a lot and test sessions are "easy" ones.
    -> per-session CV F1 + correlation with signal-quality metrics.
H2  Test participants also appear in train (same person / same band placement).
    -> session-identification model. If a held-out train session's windows are
       confidently attributed to ONE other train session, sessions share people;
       if each test file is attributed to one train session much more
       consistently than a truly unseen session would be, test overlaps train.

Run: python -u experiments/exp003_session_analysis.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from src.cv import balanced_weights, lgb_cv
from src.data import load, make_test_windows, make_train_windows
from src.features import cached_extract

tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
F = cached_extract(X, "train_w14_s01")
Xte, mte = make_test_windows(te)
Fte = cached_extract(Xte, "test")
ok = m.n.values >= 200
y, g = m.y.values, m.file_id.values
evalw = (m[ok].assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index.sort_values())
is_eval = np.zeros(len(m), bool); is_eval[evalw] = True


def session_norm_ref(F, groups, ref_mask):
    gg = pd.Series(groups, index=F.index)
    mu = F[ref_mask].groupby(gg[ref_mask]).mean()
    sd = F[ref_mask].groupby(gg[ref_mask]).std().replace(0, 1)
    return (F - mu.loc[gg].values) / (sd.loc[gg].values + 1e-9)


# ---------------- H1: per-session F1 (exp002 variant B) ----------------
Fn = session_norm_ref(F, g, is_eval)
folds = [(trn[ok[trn]], va[is_eval[va]]) for trn, va in GroupKFold(7).split(Fn, y, g)]
oof, _ = lgb_cv(Fn, y, g, folds=folds, sample_weight=balanced_weights(y))
pred = oof.argmax(1)
ev = m[is_eval].assign(pred=pred[is_eval])
per = ev.groupby("file_id").apply(lambda d: f1_score(d.y, d.pred, average="macro"), include_groups=False).rename("f1")

# signal-quality metrics per session, computed on the test-like windows only
q = pd.DataFrame({
    "hp_level": F.loc[is_eval, "hp_level"].groupby(g[is_eval]).median(),          # muscle-band loudness
    "lf_level": F.loc[is_eval, [f"lf_logstd_{k}" for k in range(8)]].mean(1).groupby(g[is_eval]).median(),  # drift
    "rows": m.loc[is_eval, "n"].groupby(g[is_eval]).median(),                     # packet loss
    "rest_vs_gesture_level": (F.loc[is_eval, "hp_level"].groupby([g[is_eval], m.label.values[is_eval] == "rest"]).median()
                              .unstack().pipe(lambda d: d[False] - d[True])),     # contraction contrast
})
q["f1"] = per
print("== H1: per-session test-like macro-F1 ==")
print(per.describe().round(3).to_string())
print("sessions sorted by F1:", per.sort_values().round(2).to_dict())
print("\nSpearman correlation of session F1 with quality metrics:")
for c in ["hp_level", "lf_level", "rows", "rest_vs_gesture_level"]:
    r, p = spearmanr(q[c], q.f1); print(f"  {c:24s} rho={r:+.2f}  p={p:.3f}")
qt = pd.DataFrame({
    "hp_level": Fte.hp_level.groupby(mte.file_id.values).median(),
    "lf_level": Fte[[f"lf_logstd_{k}" for k in range(8)]].mean(1).groupby(mte.file_id.values).median(),
    "rows": mte.n.groupby(mte.file_id.values).median(),
})
print("\nquality metrics: train sessions (quartiles) vs test files")
print(q[["hp_level", "lf_level", "rows"]].describe().loc[["25%", "50%", "75%"]].round(2).to_string())
print(qt.round(2).to_string())

# ---------------- H2: session identification ----------------
# raw (un-normalised) features carry the session "fingerprint" (placement, contact, anatomy)
P = dict(n_estimators=150, learning_rate=0.1, num_leaves=15, colsample_bytree=0.5, verbose=-1)
Fid = F[ok].reset_index(drop=True); gid = g[ok]


def fit_predict(train_idx, pred_X):
    clf = lgb.LGBMClassifier(**P, n_jobs=1).fit(Fid.iloc[train_idx], gid[train_idx])
    return clf.classes_, clf.predict_proba(pred_X)


def concentration(classes, proba, groups):
    """per held-out group: share of windows whose top-1 session is the group's most common pick."""
    top = classes[proba.argmax(1)]
    d = pd.DataFrame({"grp": groups, "top": top, "pmax": proba.max(1)})
    return d.groupby("grp").apply(lambda s: pd.Series({
        "top_session": s.top.mode().iloc[0], "top_share": (s.top == s.top.mode().iloc[0]).mean(),
        "mean_pmax": s.pmax.mean()}), include_groups=False)

# (a) unseen sessions: train the ID model on 24 sessions, look at the 4 held out
gkf = list(GroupKFold(7).split(Fid, gid, gid))
res = Parallel(n_jobs=7)(delayed(fit_predict)(trn, Fid.iloc[va]) for trn, va in gkf)
unseen = pd.concat([concentration(c, p, gid[va]) for (c, p), (_, va) in zip(res, gkf)])
# (b) seen sessions sanity check: train on first 70% of each session's windows, test on last 30%
pos = pd.Series(np.arange(len(gid))).groupby(gid).rank(pct=True).values
c, p = fit_predict(np.flatnonzero(pos <= 0.7), Fid.iloc[np.flatnonzero(pos > 0.7)])
seen_acc = (c[p.argmax(1)] == gid[pos > 0.7]).mean()
# (c) test files against all 28 train sessions
c, p = fit_predict(np.arange(len(gid)), Fte)
test_conc = concentration(c, p, mte.file_id.values)

print("\n== H2: session identification ==")
print(f"seen sessions (later windows of a known session): top-1 accuracy = {seen_acc:.2f}  (chance 0.04)")
print("unseen train sessions -> how concentrated are predictions on one other session?")
print(unseen[["top_share", "mean_pmax"]].astype(float).describe().loc[["mean", "50%", "max"]].round(2).to_string())
print("most concentrated unseen sessions:", unseen.sort_values("top_share", ascending=False).head(6)
      .apply(lambda r: f"{int(r.name)}->{int(r.top_session)} ({r.top_share:.2f})", axis=1).tolist())
print("test files:")
print(test_conc.round(2).to_string())

# ---------------- does having a "twin" session in train help? ----------------
unseen.index = unseen.index.astype(int)
both = pd.DataFrame({"f1": per, "twin_share": unseen.top_share.astype(float), "twin": unseen.top_session.astype(int)})
r, p = spearmanr(both.twin_share, both.f1)
print(f"\nSpearman(session F1, twin concentration) rho={r:+.2f} p={p:.3f}")
both["has_twin"] = both.twin_share >= 0.9
print(both.groupby("has_twin").f1.agg(["count", "mean", "median"]).round(3).to_string())

# ---------------- likely "people": connected components of strong session matches ----------------
parent = {s: s for s in both.index}
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for s, row in both.iterrows():
    if row.twin_share >= 0.9:
        parent[find(s)] = find(int(row.twin))
groups = pd.Series({s: find(s) for s in both.index})
clusters = groups.groupby(groups).apply(lambda s: sorted(s.index.tolist())).tolist()
print(f"\nsession clusters linked by >=0.9 twin matches ({len(clusters)} groups):")
for c in sorted(clusters, key=len, reverse=True):
    print("  ", c, " mean F1 =", round(both.f1[c].mean(), 2))
