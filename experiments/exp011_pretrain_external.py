"""exp011: pretrain the CNN's EMG encoder on 655 external people, then fine-tune on our data.

External data (CC BY 4.0, see src/external.py): EMG-EPN-612 (612 people, Myo armband on the
forearm) and GRABMyo (43 people x 3 days, forearm + wrist electrode rings). Every window is
converted to our format (1.4 s, 250 Hz, 8 channels) and preprocessed exactly like ours
(mains notch, band-pass, per-session channel scaling).

Pretraining = supervised gesture classification with one output block per dataset (EPN 6
classes, GRABMyo 17 classes). The loss only compares logits inside the sample's own block.
IMU input is zero (no compatible IMU), so only the EMG layers are transferred. 5% of the
external PEOPLE are held out to report cross-person accuracy while pretraining.

Fine-tuning on our 28 sessions uses the same folds and config as exp010. exp010 is the
from-scratch control. Variants: full fine-tune (lr 3e-3 and 1e-3), and a frozen EMG encoder
(only the IMU branch and classifier train), which measures how good the transferred
features are on their own.

Run: python -I -u experiments/exp011_pretrain_external.py 2>&1 | tee logs/exp011.log
"""
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.data import ROOT, load, make_test_windows, make_train_windows
from src.external import EPN_CLASSES, GRAB_CLASSES, balanced_reference, load_epn612, load_grabmyo, prepare_emg
from src.folds import make_folds
from src.nn import (DEVICE, AugCfg, EMGNet, TrainCfg, augment, center_crop, predict, prepare, session_scale,
                    to_device, train_model)
from src.preprocess import notch_mains_all

T0 = time.time()
CACHE = ROOT / "data/processed/external"
CACHE.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models/pretrained"
MODELS.mkdir(parents=True, exist_ok=True)
CFG = TrainCfg(epochs=40, model_kw=dict(F=128, imu_F=48))      # = notebook 03 / exp010
EMG_LAYERS = ("temporal.", "spatial.", "bn.", "emg_head.")
log = lambda msg: print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


# ------------------------------------------------------------------ 1. external windows (cached)
def cached(name, fn):
    px, pm = CACHE / f"{name}_X.npy", CACHE / f"{name}_meta.parquet"
    if px.exists():
        return np.load(px), pd.read_parquet(pm)
    X, meta = fn()
    np.save(px, X)
    meta.to_parquet(pm)
    return X, meta


Xe, Me = cached("epn612", load_epn612)
log(f"EPN-612: {len(Xe):,} windows, {Me.session.nunique()} people")
Xg, Mg = cached("grabmyo", load_grabmyo)
log(f"GRABMyo: {len(Xg):,} windows, {Mg.session.nunique()} person-day-views")

Ae = session_scale(prepare_emg(Xe), Me.session.values, balanced_reference(Me, "noGesture"))
Ag = session_scale(prepare_emg(Xg), Mg.session.values, balanced_reference(Mg, "Rest"))
A = np.concatenate([Ae, Ag]).astype(np.float16)
del Xe, Xg, Ae, Ag
NE = len(EPN_CLASSES)
yb = np.r_[Me.y.values, Mg.y.values + NE].astype(np.int64)            # global class index 0..22
dom = np.r_[np.zeros(len(Me), int), np.ones(len(Mg), int)]
person = np.r_[Me.session.values, ("grab_" + Mg.session.str.split("_").str[1]).values]
rng = np.random.default_rng(0)
people = np.unique(person)
held = set(rng.choice(people, int(0.05 * len(people)), replace=False))
is_val = np.array([p in held for p in person])
TRN, VAL = np.flatnonzero(~is_val), np.flatnonzero(is_val)
log(f"external pretraining set: {len(TRN):,} windows | held-out people: {len(held)} ({len(VAL):,} windows) | "
    f"tensor {A.nbytes / 1e9:.1f} GB fp16")

A_gpu = torch.as_tensor(A).to(DEVICE)
y_gpu = torch.as_tensor(yb, device=DEVICE)
d_gpu = torch.as_tensor(dom, device=DEVICE)
N_CLS = NE + len(GRAB_CLASSES)
BLOCK = torch.zeros(2, N_CLS, dtype=torch.bool, device=DEVICE)
BLOCK[0, :NE] = True
BLOCK[1, NE:] = True


def with_imu(xb):
    return torch.cat([xb.float(), torch.zeros(len(xb), 6, xb.shape[2], device=DEVICE)], 1)


@torch.no_grad()
def external_accuracy(model, idx):
    model.eval()
    acc = []
    for d in (0, 1):
        ii = idx[dom[idx] == d]
        hit = 0
        for k in range(0, len(ii), 4096):
            jb = torch.as_tensor(ii[k:k + 4096], device=DEVICE)
            lg = model(center_crop(with_imu(A_gpu[jb]), 288))[:, BLOCK[d]]
            hit += (lg.argmax(1) == (y_gpu[jb] - (0 if d == 0 else NE))).sum().item()
        acc.append(hit / max(len(ii), 1))
    return acc


def pretrain(tag, idx, epochs=8, batch=512, lr=3e-3, rot_p=0.3):
    torch.manual_seed(0)
    model = EMGNet(n_cls=N_CLS, **CFG.model_kw).to(DEVICE)
    aug = AugCfg(rot_p=rot_p)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = math.ceil(len(idx) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.2)
    idx_gpu = torch.as_tensor(idx, device=DEVICE)
    for ep in range(epochs):
        model.train()
        perm = idx_gpu[torch.randperm(len(idx), device=DEVICE)]
        tot = torch.zeros((), device=DEVICE)
        for b in tqdm(range(steps), desc=f"pretrain {tag} epoch {ep + 1}/{epochs}", mininterval=5, leave=False):
            ib = perm[b * batch:(b + 1) * batch]
            logits = model(augment(with_imu(A_gpu[ib]), aug)).masked_fill(~BLOCK[d_gpu[ib]], -1e4)
            loss = Fn.cross_entropy(logits, y_gpu[ib])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(ib)
        a_epn, a_grab = external_accuracy(model, VAL)
        log(f"pretrain {tag} epoch {ep + 1}/{epochs}: loss {tot.item() / len(idx):.3f} | held-out PEOPLE accuracy: "
            f"EPN-612 {a_epn:.3f} (6 classes) | GRABMyo {a_grab:.3f} (17 classes)")
    path = MODELS / f"emgnet_ext_{tag}.pt"
    torch.save(model.state_dict(), path)
    return path


W_ALL = pretrain("epn+grab", TRN)
del A_gpu
torch.mps.empty_cache() if DEVICE.type == "mps" else None

# ------------------------------------------------------------------ 2. fine-tune on our data
tr, te = load("train"), load("test")
X, m = make_train_windows(tr, stride=0.1)
ok = m.n.values >= 200
X = [X[i] for i in np.flatnonzero(ok)]
m = m[ok].reset_index(drop=True)
y, s = m.y.values, m.file_id.values
ref = np.zeros(len(m), bool)
ref[m.assign(d=(m.rel_pos - 0.6).abs()).sort_values("d").groupby("seg_id").head(1).index] = True
Xte, mte = make_test_windows(te)
fte = mte.file_id.values
Ao = to_device(session_scale(prepare(notch_mains_all(X)), s, ref))
Ao_te = to_device(session_scale(prepare(notch_mains_all(Xte)), fte + 100, np.ones(len(Xte), bool)))
mf1 = lambda a, b: f1_score(a, b, average="macro", labels=range(6))


def hungarian(p, groups):
    out = p.argmax(1).copy()
    for g in np.unique(groups):
        i = np.flatnonzero(groups == g)
        n = len(i)
        k = math.ceil(n / 10)
        sl = np.repeat(np.arange(6), [n - 5 * k] + [k] * 5)
        r, c = linear_sum_assignment(-np.log(np.clip(p[i], 1e-9, None))[:, sl])
        out[i[r]] = sl[c]
    return out


def cv(cfg, tag):
    out = {}
    for sch in ("session", "person"):
        o = np.zeros((len(y), 6))
        for k, (trn, va) in enumerate(make_folds(s, sch)):
            vv = va[ref[va]]
            model, _ = train_model(Ao[trn], y[trn], cfg, progress=f"{tag} | {sch} fold {k}")
            o[vv] = predict(model, Ao[vv], cfg.aug.crop)
        out[sch] = o
        log(f"{tag:28s} {sch:7s} CV macro-F1 (argmax): {mf1(y[ref], o[ref].argmax(1)):.3f}")
    return out


SCRATCH = np.load(ROOT / "data/processed/oof/cnn_notched.npz")
RES = {"scratch (exp010 control)": {sch: SCRATCH[f"oof_{sch}"] for sch in ("session", "person")}}
VARIANTS = {
    "pretrained, fine-tune lr 3e-3": replace(CFG, init=str(W_ALL)),
    "pretrained, fine-tune lr 1e-3": replace(CFG, init=str(W_ALL), lr=1e-3),
    "pretrained, EMG layers frozen": replace(CFG, init=str(W_ALL), freeze=EMG_LAYERS),
}
for tag, cfg in VARIANTS.items():
    RES[tag] = cv(cfg, tag)

# ------------------------------------------------------------------ 3. alone and inside the ensemble
LG = np.load(ROOT / "data/processed/oof/lgbm_riemann_notched.npz")
rows = []
for tag, o in RES.items():
    r = {"variant": tag}
    for sch in ("session", "person"):
        r[f"CNN {sch}"] = mf1(y[ref], o[sch][ref].argmax(1))
    best = None
    for w in np.round(np.linspace(0, 1, 11), 1):
        sc = []
        for sch in ("session", "person"):
            p = (w * o[sch] + (1 - w) * LG[f"oof_{sch}"])[ref]
            sc += [mf1(y[ref], p.argmax(1)), mf1(y[ref], hungarian(p, s[ref]))]
        if best is None or np.mean(sc) > np.mean(best[1]):
            best = (w, sc)
    r.update({"blend w": best[0], "ens session argmax": best[1][0], "ens session Hungarian": best[1][1],
              "ens person argmax": best[1][2], "ens person Hungarian": best[1][3], "ens mean": np.mean(best[1])})
    rows.append(r)
T = pd.DataFrame(rows).set_index("variant")
pd.set_option("display.width", 250)
print("\n=== CNN alone (argmax macro-F1) and inside the ensemble with the notched covariance LightGBM ===")
print(T.round(3).to_string())
T.to_csv(ROOT / "experiments/exp011_pretrain_external.csv")

# ------------------------------------------------------------------ 4. test predictions for the best pretrained variant
best_tag = T.drop(index="scratch (exp010 control)")["ens mean"].idxmax()
cfg = {**VARIANTS}[best_tag]
p_te = np.zeros((len(Xte), 6))
for seed in range(3):
    model, _ = train_model(Ao, y, replace(cfg, seed=seed), progress=f"final {best_tag} seed {seed}")
    p_te += predict(model, Ao_te, cfg.aug.crop) / 3
np.savez(ROOT / "data/processed/oof/cnn_pretrained.npz", oof_session=RES[best_tag]["session"],
         oof_person=RES[best_tag]["person"], test=p_te, ref=ref, y=y, s=s)
log(f"saved cnn_pretrained.npz for '{best_tag}'")
