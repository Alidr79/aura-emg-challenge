"""Cross-validation fold schemes.

exp003 showed that the 28 train sessions come from ~20 people (repeat
recordings), and that test files match specific train sessions, so test
people probably overlap train people. We therefore track TWO scores:

session CV  GroupKFold over sessions, with sessions of the same person spread
            over *different* folds -> every held-out session of a multi-session
            person has a "twin" in the training folds. Scored on twin sessions
            this approximates the public LB (test people seen in train).
person CV   GroupKFold over people -> a person is never in train and val at
            once. Approximates the live check with brand-new users.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold

# Likely people: connected components of session-identification links with
# match share >= 0.6, averaged over 3 different fold splits (exp003 /
# experiments/exp003_session_match_matrix.csv; notebook 02 §3 re-derives it).
# 28 sessions -> 13 people; only sessions 8 and 22 have no other session.
SESSION_CLUSTERS = [[1, 5, 12, 14], [2, 27, 28], [17, 18, 26], [3, 20], [4, 21], [6, 25],
                    [7, 19], [9, 13], [10, 24], [11, 23], [15, 16]]
TWIN_SESSIONS = sorted(s for c in SESSION_CLUSTERS for s in c)


def person_of(session: int) -> int:
    for c in SESSION_CLUSTERS:
        if session in c:
            return min(c)
    return int(session)


def _assign_session_folds(sessions, n_splits):
    """Greedy: big clusters first, each member to a different (currently smallest) fold."""
    sessions = sorted(set(int(s) for s in sessions))
    clusters = [c for c in SESSION_CLUSTERS if all(s in sessions for s in c)]
    clustered = {s for c in clusters for s in c}
    clusters += [[s] for s in sessions if s not in clustered]
    clusters.sort(key=len, reverse=True)
    load = np.zeros(n_splits, int)
    fold = {}
    for c in clusters:
        order = np.argsort(load, kind="stable")
        for s, f in zip(c, order):
            fold[s] = int(f)
            load[f] += 1
    return fold


def make_folds(sessions_per_row, scheme: str = "session", n_splits: int = 7):
    """List of (train_idx, val_idx) over rows, grouped by session or person."""
    s = np.asarray(sessions_per_row).astype(int)
    idx = np.arange(len(s))
    if scheme == "session":
        fold = _assign_session_folds(s, n_splits)
        f = np.array([fold[v] for v in s])
        return [(idx[f != k], idx[f == k]) for k in range(n_splits)]
    if scheme == "person":
        p = np.array([person_of(v) for v in s])
        return list(GroupKFold(n_splits).split(idx, groups=p))
    raise ValueError(scheme)
