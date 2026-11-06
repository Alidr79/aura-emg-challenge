"""exp006: due-diligence check: are test windows cut from the train recordings?

Test actions are mean-centred, so raw values can't be compared directly, but
sample-to-sample differences survive centring: diff(x - mean) == diff(x).
We fingerprint every 3 consecutive 8-channel EMG differences (rounded to
integers) in all train files and look up the fingerprints of every test action.
If a test action is a slice of a train recording, most of its fingerprints hit
the same train file at a consistent row offset.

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

# ---------------------------------------------------------------- what do the matched actions tell us?
from src.data import guided_segments, CLASSES  # noqa: E402

if len(found):
    seg = guided_segments(tr)
    info = []
    for aid, r in found.iterrows():
        f, off = int(r.file), int(r.offset)
        d = tr[tr.file_id == f].reset_index(drop=True)
        n = (te.action_id == aid).sum()
        rows_ = d.iloc[off:off + n]
        labs = rows_.label.dropna().unique()
        start_global = d.index[off]
        # which guided segment does the window sit in, and where?
        sg = seg[(seg.file_id == f)]
        gstart = tr.index[tr.file_id == f][0] + off          # global row index of action start
        s_ = sg[(sg.start <= gstart) & (sg.end > gstart)]
        if len(s_):
            s_ = s_.iloc[0]
            t0 = rows_.t.iloc[0]
            info.append((aid, labs[0] if len(labs) == 1 else "|".join(map(str, labs)), s_.label, s_.dur,
                         t0 - s_.t0, (t0 - s_.t0) / max(s_.dur - 1.4, 1e-9), n))
        else:
            info.append((aid, "|".join(map(str, labs)), None, np.nan, np.nan, np.nan, n))
    I = pd.DataFrame(info, columns=["action", "label_in_rows", "segment_label", "seg_dur", "start_offset_s", "rel_pos", "n"])
    print("\nmatched actions: class counts (from the train labels):", I.segment_label.value_counts().to_dict())
    print("window start offset inside its guided segment (seconds), by class:")
    print(I.groupby(I.segment_label.eq("rest").map({True: "rest", False: "gesture"})).start_offset_s.describe().round(3).to_string())
    print("relative position (0 = segment start, 1 = latest possible 1.4 s start), gestures:")
    print(I[I.segment_label != "rest"].rel_pos.describe().round(3).to_string())
    print("labels inside each window consistent with its segment:", (I.label_in_rows == I.segment_label).mean().round(3))

    # how did our clean (leak-free) submissions do on these 60 actions? (in-sample: session 23 was in training)
    truth = I.set_index("action").segment_label
    for sub in ["exp002_lgbm_baseline", "nb02_lgbm", "nb03_cnn", "nb03_ensemble"]:
        p = pd.read_csv(ROOT / f"submissions/{sub}.csv").set_index("action_id").gesture.reindex(truth.index)
        from sklearn.metrics import f1_score
        print(f"  {sub:22s} on the 60 matched actions: accuracy {np.mean(p.values == truth.values):.3f}, "
              f"macro-F1 {f1_score(truth.values, p.values, average='macro'):.3f}")

    # the other 50 actions of test file 3
    rest50 = per_action[(per_action.test_file == 3) & (per_action.match_share < 0.5)].index
    print(f"\ntest file 3: {len(rest50)} actions NOT found in train")
