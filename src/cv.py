"""Session-grouped cross-validation, tuned for Apple Silicon.

LightGBM has no MPS (GPU) backend, so it runs on CPU. Measured on the M5 Max
(6 performance + 12 efficiency cores), 7-fold CV with 158 features:
    sequential folds, 6 threads each ........ 58 s
    7 folds in parallel x 2 threads each ..... 17 s
    7 folds in parallel x 1 thread each ...... 15 s   <- default here
More threads per model is *slower* (efficiency cores + sync overhead), so we
parallelise across folds instead of inside one model.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

LGB_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
)


def _fit_predict(Xtr, ytr, Xva, params, threads, sample_weight=None, yva=None):
    clf = lgb.LGBMClassifier(**params, n_jobs=threads)
    if yva is None:
        clf.fit(Xtr, ytr, sample_weight=sample_weight)
    else:  # record learning curves (loss per boosting round) on train and validation
        clf.fit(Xtr, ytr, sample_weight=sample_weight, eval_X=(Xtr, Xva), eval_y=(ytr, yva),
                eval_names=["train", "val"])
    return clf, clf.predict_proba(Xva)


def lgb_cv(F: pd.DataFrame, y, groups, params=None, n_splits=7, workers=7, threads=1,
           sample_weight=None, task="multiclass", folds=None, record_curves=False):
    """Out-of-fold predictions with folds trained in parallel processes.

    `folds`: optional precomputed list of (train_idx, val_idx); default is
    GroupKFold(n_splits) over `groups` (one session never spans train and val).
    `record_curves`: keep per-round train/val loss in each model's `evals_result_`.

    Returns (oof, models): oof is (n, n_classes) probabilities for multiclass
    or (n,) positive-class probabilities for task="binary".
    """
    params = {**LGB_PARAMS, **(params or {})}
    y = np.asarray(y)
    if folds is None:
        folds = list(GroupKFold(n_splits).split(F, y, groups))
    sw = None if sample_weight is None else np.asarray(sample_weight)
    res = Parallel(n_jobs=workers, backend="loky")(
        delayed(_fit_predict)(F.iloc[tr], y[tr], F.iloc[va], params, threads,
                              None if sw is None else sw[tr], y[va] if record_curves else None)
        for tr, va in folds
    )
    n_cls = res[0][1].shape[1]
    oof = np.zeros((len(F), n_cls))
    for (tr, va), (_, p) in zip(folds, res):
        oof[va] = p
    if task == "binary":
        oof = oof[:, 1]
    return oof, [r[0] for r in res]


def macro_f1(y, proba) -> float:
    return f1_score(y, np.asarray(proba).argmax(1), average="macro")


def balanced_weights(y) -> np.ndarray:
    """Per-sample weights so every class has equal total weight (macro-F1 friendly)."""
    y = np.asarray(y)
    cls, cnt = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(cls) * n) for c, n in zip(cls, cnt)}
    return np.array([w[v] for v in y])
