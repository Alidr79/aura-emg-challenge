"""exp002: LightGBM baseline with a test-like validation protocol.

Lessons applied:
  exp000 -> session normalisation helps; EMG band + IMU together.
  exp001 -> test windows come from the middle/late "hold" of each segment
            (rel_pos ~0.5-0.8), one per segment, ~50% rest.

Validation ("test-like"): GroupKFold by session; scored on exactly one window
per guided segment at rel_pos ~= 0.6, so class mix (~50% rest) and window
position match the test set.

Variants:
  A  train on all positions,        raw features
  B  train on all positions,        session-normalised
  C  train on hold (0.4<=r<=0.9),   session-normalised
Session-normalisation stats come from the session's test-like windows
(one per segment), so train and test sessions are normalised the same way.

Run: python -u experiments/exp002_lgbm_baseline.py [--submit-file]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.cv import balanced_weights, lgb_cv
from src.data import CLASSES, load, make_test_windows, make_train_windows
from src.features import cached_extract

R_EVAL = 0.6
tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
F = cached_extract(X, "train_w14_s01")
Xte, mte = make_test_windows(te)
Fte = cached_extract(Xte, "test")
ok = m.n.values >= 200  # drop badly broken windows
y, g = m.y.values, m.file_id.values

# one test-like window per segment
evalw = (m[ok].assign(d=(m.rel_pos - R_EVAL).abs()).sort_values("d")
         .groupby("seg_id").head(1).index.sort_values())
is_eval = np.zeros(len(m), bool); is_eval[evalw] = True
print(f"train windows: {ok.sum()} | test-like eval windows: {is_eval.sum()} "
      f"(rest share {np.mean(m.label.values[is_eval] == 'rest'):.2f})")


def session_norm_ref(F, groups, ref_mask):
    """z-score per session using stats from that session's reference (test-like) windows."""
    g = pd.Series(groups, index=F.index)
    mu = F[ref_mask].groupby(g[ref_mask]).mean()
    sd = F[ref_mask].groupby(g[ref_mask]).std().replace(0, 1)
    return (F - mu.loc[g].values) / (sd.loc[g].values + 1e-9)


Fn = session_norm_ref(F, g, is_eval)
Fte_n = session_norm_ref(Fte, mte.file_id.values, np.ones(len(Fte), bool))

hold = (m.label.values == "rest") | ((m.rel_pos.values >= 0.4) & (m.rel_pos.values <= 0.9))
variants = {
    "A all-pos raw":       (F,  ok),
    "B all-pos sessnorm":  (Fn, ok),
    "C hold sessnorm":     (Fn, ok & hold),
}

from sklearn.model_selection import GroupKFold
results = {}
for name, (FF, train_mask) in variants.items():
    # folds by session over ALL windows; train on train_mask rows, score eval rows of held-out sessions
    folds = []
    for trn, va in GroupKFold(7).split(FF, y, g):
        folds.append((trn[train_mask[trn]], va[is_eval[va]]))
    w = balanced_weights(y)  # equal total weight per class
    oof, _ = lgb_cv(FF, y, g, folds=folds, sample_weight=w)
    pred = oof[is_eval].argmax(1)
    f1 = f1_score(y[is_eval], pred, average="macro")
    pc = f1_score(y[is_eval], pred, average=None)
    results[name] = (f1, oof)
    print(f"{name:22s} test-like macro-F1 = {f1:.3f} | " + " ".join(f"{c}:{v:.2f}" for c, v in zip(CLASSES, pc)), flush=True)

best = max(results, key=lambda k: results[k][0])
print(f"\nbest: {best}")
cm = confusion_matrix(y[is_eval], results[best][1][is_eval].argmax(1))
print("confusion matrix (rows = true, cols = predicted):")
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())

if "--submit-file" in sys.argv:
    import lightgbm as lgb
    from src.cv import LGB_PARAMS
    FF, train_mask = variants[best]
    Ftest = Fte_n if FF is Fn else Fte
    clf = lgb.LGBMClassifier(**LGB_PARAMS, n_jobs=6).fit(FF[train_mask], y[train_mask],
                                                          sample_weight=balanced_weights(y)[train_mask])
    p = clf.predict_proba(Ftest)
    subm = pd.DataFrame({"action_id": mte.action_id, "gesture": np.array(CLASSES)[p.argmax(1)]})
    out = Path(__file__).resolve().parents[1] / "submissions/exp002_lgbm_baseline.csv"
    subm.to_csv(out, index=False)
    np.save(out.with_suffix(".proba.npy"), p)
    print(f"\nwrote {out}  | predicted class counts: {subm.gesture.value_counts().to_dict()}")
    print("per test file rest share:", subm.assign(f=mte.file_id.values).groupby("f").gesture.apply(lambda s: round((s == 'rest').mean(), 2)).to_dict())
