"""exp000 — feature-group probe: which signals carry cross-session gesture info? (7-fold GroupKFold by session, LightGBM)

Run: python -u experiments/exp000_feature_probe.py   (10 configs x 7 folds; takes a while, LightGBM uses all cores)
"""
import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.signal import welch, butter, sosfiltfilt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from src.data import load, make_train_windows, make_test_windows
from src.preprocess import FS, filter_emg

tr = load("train")
X, m = make_train_windows(tr)
keep = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(keep)]; m = m[keep].reset_index(drop=True)
sos_lp = butter(4, 20, "lowpass", fs=FS, output="sos")

def feats(x):
    e = x[:, :8]; ef = filter_emg(e); el = sosfiltfilt(sos_lp, e - e.mean(0), axis=0, padlen=min(27, len(e) - 1))
    imu = x[:, 8:]
    d = {}
    lr = np.log(ef.std(0) + 1e-6)
    for k in range(8):
        d[f"hp_logrms_{k}"] = lr[k]; d[f"hp_pat_{k}"] = lr[k] - lr.mean()
        d[f"lf_logstd_{k}"] = np.log(el[:, k].std() + 1e-6)
    d["hp_level"] = lr.mean()
    f, p = welch(ef, fs=FS, nperseg=64, axis=0); p = p.mean(1); p /= p.sum()
    for lo, hi in [(20, 35), (35, 50), (50, 70), (70, 90), (90, 115)]:
        d[f"hp_band_{lo}"] = p[(f >= lo) & (f < hi)].sum()
    c = np.corrcoef(ef.T); iu = np.triu_indices(8, 1)
    for j, v in enumerate(c[iu]): d[f"hp_corr_{j}"] = v
    cl = np.corrcoef(el.T)
    for j, v in enumerate(cl[iu]): d[f"lf_corr_{j}"] = v
    # half-window dynamics
    h = len(ef) // 2
    d["hp_halfratio"] = np.log(ef[h:].std() + 1e-6) - np.log(ef[:h].std() + 1e-6)
    for k, nme in enumerate(["ax", "ay", "az", "gx", "gy", "gz"]):
        s = imu[:, k]
        d[f"imu_logstd_{nme}"] = np.log(s.std() + 1e-6)
        d[f"imu_range_{nme}"] = s.max() - s.min()
        d[f"imu_first_{nme}"] = s[: len(s) // 4].mean()   # start-of-window offset vs mean (direction of motion)
        d[f"imu_last_{nme}"] = s[-len(s) // 4:].mean()
    return d

F = pd.DataFrame([feats(x) for x in X])
y = m.y.values; g = m.file_id.values

def cv(cols, session_norm=False, name=""):
    A = F[cols].copy()
    if session_norm:
        A = A.groupby(g).transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    oof = np.zeros((len(A), 6))
    for trn, val in GroupKFold(7).split(A, y, g):
        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", verbose=-1)
        clf.fit(A.iloc[trn], y[trn]); oof[val] = clf.predict_proba(A.iloc[val])
    f1 = f1_score(y, oof.argmax(1), average="macro")
    pc = f1_score(y, oof.argmax(1), average=None).round(2)
    print(f"{name:38s} sn={int(session_norm)}  macroF1={f1:.3f}  per-class={pc}")

grp = lambda p: [c for c in F.columns if c.startswith(p)]
sets = {
    "EMG high-pass (20-115 Hz)": grp("hp_"),
    "EMG low-freq (<20 Hz)": grp("lf_"),
    "IMU": grp("imu_"),
    "EMG hp + IMU": grp("hp_") + grp("imu_"),
    "ALL": list(F.columns),
}
for sn in (False, True):
    for k, v in sets.items():
        cv(v, sn, k)
