"""exp001: where inside each guided segment were the test windows cut?

Hypothesis: each test file = one session, one 1.4 s window per guided segment
(30 gestures + ~30 long rests = 60). For a candidate relative position r
(0 = segment start, 0.5 = centred, 1 = segment end) we build a train set with
exactly one window per segment at r, then run *adversarial validation*:
a classifier tries to tell train windows from test windows. The r whose
windows are hardest to distinguish from test (lowest AUC) is the most likely
cutting rule.

Features are session-normalised (z-scored within each session / test file) so
the classifier can't win just by spotting "different person".

Run: python -u experiments/exp001_test_window_position.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.cv import lgb_cv
from src.data import load, make_test_windows, make_train_windows
from src.features import cached_extract, session_normalize

tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
F = cached_extract(X, "train_w14_s01")
Xte, mte = make_test_windows(te)
Fte = cached_extract(Xte, "test")
print(f"train windows (stride 0.1 s): {len(X)} | test actions: {len(Xte)}")

# test files as their own sessions (ids 101..105 so they never collide with train)
Fte_n = session_normalize(Fte, mte.file_id + 100)

def foldwise_auc(A, is_test, groups):
    """Adversarial AUC computed *inside* each fold, then averaged.

    Pooling out-of-fold scores across folds is biased here: every group is
    all-train or all-test, so each fold's baseline shifts with its test share
    (that produced AUC < 0.5 in the first run). StratifiedGroupKFold puts test
    files in every fold; per-fold AUC removes the baseline shift.
    """
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(A, is_test, groups))
    oof, _ = lgb_cv(A, is_test, groups, params=dict(n_estimators=200), workers=5, task="binary", folds=folds)
    aucs = [roc_auc_score(is_test[va], oof[va]) for _, va in folds if 0 < is_test[va].mean() < 1]
    return float(np.mean(aucs))


rows = []
for r in np.round(np.arange(0, 1.0001, 0.1), 2):
    # one window per segment: the one whose rel_pos is closest to r
    pick = (m.assign(d=(m.rel_pos - r).abs())
              .sort_values("d").groupby("seg_id").head(1).index.sort_values())
    Fr = session_normalize(F.loc[pick].reset_index(drop=True), m.file_id.values[pick])
    A = pd.concat([Fr, Fte_n], ignore_index=True)
    is_test = np.r_[np.zeros(len(Fr)), np.ones(len(Fte_n))]
    groups = np.r_[m.file_id.values[pick], mte.file_id.values + 100]
    for name, cols in [("all", A.columns),
                       ("imu", [c for c in A.columns if c.startswith("imu_")]),
                       ("emg_hp", [c for c in A.columns if c.startswith("hp_")])]:
        rows.append((r, name, foldwise_auc(A[list(cols)], is_test, groups)))
    print(f"r={r:.3f}  " + "  ".join(f"{n}:{a:.3f}" for rr, n, a in rows if rr == r), flush=True)

res = pd.DataFrame(rows, columns=["rel_pos", "features", "adv_auc"]).pivot(index="rel_pos", columns="features", values="adv_auc")
print("\nAdversarial AUC (0.5 = indistinguishable from test; lower = better match):")
print(res.round(3).to_string())
out = Path(__file__).with_suffix(".csv")
res.to_csv(out)
print("saved", out)
