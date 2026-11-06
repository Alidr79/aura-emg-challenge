"""exp006: due-diligence check: are test windows cut from the train recordings?

Test actions are mean-centred, so raw values can't be compared directly, but
sample-to-sample differences survive centring: diff(x - mean) == diff(x).
We fingerprint every 3 consecutive 8-channel EMG differences (rounded to
integers) in all train files and look up the fingerprints of every test action.
If a test action is a slice of a train recording, most of its fingerprints hit
the same train file at a consistent row offset.

COMPLIANCE: the competition rules forbid obtaining, reconstructing or using hidden
test labels, and require suspected leakage to be reported privately to the host.
This script therefore only DETECTS overlap (which test file / train file, how many
actions) so it can be reported. It deliberately does not look up any labels, and
nothing from it is used by our models or submissions. An earlier version also
looked up the matched train labels; that analysis was removed on 2026-11-07.

Run: python -u experiments/exp006_train_test_overlap.py 2>&1 | tee logs/exp006.log
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data import EMG, ROOT, load

W = 3  # consecutive time steps per fingerprint


def step_hash(D):
    h = np.zeros(len(D), np.int64)
    with np.errstate(over="ignore"):
        for k in range(D.shape[1]):
            h = h * np.int64(1_000_003) + D[:, k]
    return h


def seq_hash(h):
    n = len(h) - W + 1
    out = h[:n].copy()
    with np.errstate(over="ignore"):
        for j in range(1, W):
            out = out * np.int64(998_244_353) + h[j:j + n]
    return out


def fingerprints(E):
    D = np.round(np.diff(E, axis=0)).astype(np.int64)
    keep = (D != 0).sum(1) >= 4                # skip flat/duplicated steps (uninformative)
    H = seq_hash(step_hash(D))
    good = np.convolve(keep.astype(int), np.ones(W, int), "valid") == W
    return H, good


tr, te = load("train"), load("test")
rows = []
for f, d in tr.groupby("file_id", sort=True):
    H, good = fingerprints(d[EMG].to_numpy())
    idx = np.flatnonzero(good)
    rows.append(pd.DataFrame({"key": H[idx], "file": f, "pos": idx}))
TK = pd.concat(rows, ignore_index=True)
dup = TK.key.duplicated(keep=False).mean()
print(f"train fingerprints: {len(TK):,} (share appearing more than once: {dup:.3%})")

rows = []
for aid, d in te.groupby("action_id", sort=True):
    H, good = fingerprints(d[EMG].to_numpy())
    idx = np.flatnonzero(good)
    rows.append(pd.DataFrame({"key": H[idx], "action": aid, "apos": idx, "test_file": d.file_id.iloc[0]}))
QK = pd.concat(rows, ignore_index=True)
print(f"test fingerprints: {len(QK):,} from {QK.action.nunique()} actions")

hits = QK.merge(TK, on="key")
per_action = QK.groupby("action").size().rename("n_fp").to_frame()
if len(hits):
    hits["offset"] = hits.pos - hits.apos
    best = (hits.groupby(["action", "file", "offset"]).size().rename("aligned").reset_index()
            .sort_values("aligned", ascending=False).drop_duplicates("action"))
    per_action = per_action.join(best.set_index("action"))
per_action["aligned"] = per_action.get("aligned", pd.Series(dtype=float)).fillna(0)
per_action["match_share"] = per_action.aligned / per_action.n_fp
per_action["test_file"] = QK.groupby("action").test_file.first()

print("\nshare of a test action's fingerprints that align to ONE train location:")
print(per_action.match_share.describe().round(3).to_string())
found = per_action[per_action.match_share >= 0.5]
print(f"\ntest actions found inside train recordings (≥50% aligned): {len(found)} / {len(per_action)}")
if len(found):
    print(found.groupby(["test_file", "file"]).size().rename("n_actions").to_string())
