"""1D-CNN for EMG + IMU windows, trained on Apple-Silicon GPU (MPS).

Speed choices for the M5 Max:
  * The whole dataset (~15k windows x 14 ch x 320 samples ~ 270 MB) lives on
    the GPU; batches are gathered by index on-device, so there is no
    DataLoader / CPU->GPU copy in the training loop.
  * Augmentations are vectorised tensor ops on the GPU.
  * Preprocessing (band-pass filtering every window) runs in parallel on all
    CPU cores with joblib.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from .preprocess import filter_emg

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
L_FIX = 320       # samples per window fed to the net (1.28 s at 250 Hz; test windows have ~330)
L_CROP = 288      # random crop length during training (time-shift augmentation)


# --------------------------------------------------------------------------- data
def _prep_chunk(xs, L):
    out = np.zeros((len(xs), 14, L), np.float32)
    for i, x in enumerate(xs):
        z = np.concatenate([filter_emg(x[:, :8]), x[:, 8:] - x[:, 8:].mean(0)], 1).T  # (14, n)
        n = z.shape[1]
        if n >= L:
            s = (n - L) // 2
            out[i] = z[:, s:s + L]
        else:
            s = (L - n) // 2
            out[i, :, s:s + n] = z
    return out


def prepare(X: list[np.ndarray], L: int = L_FIX, n_jobs: int = -1) -> np.ndarray:
    """Band-pass EMG, demean IMU, center-crop/zero-pad to L -> (N, 14, L) float32."""
    chunks = np.array_split(np.arange(len(X)), 64)
    parts = Parallel(n_jobs=n_jobs)(delayed(_prep_chunk)([X[i] for i in c], L) for c in chunks if len(c))
    return np.concatenate(parts)


def session_scale(A: np.ndarray, sessions, ref_mask) -> np.ndarray:
    """Divide every channel by its per-session median RMS (computed on the session's
    reference windows). Removes the session-specific channel loudness pattern
    (electrode contact / placement), like session-normalised features did for LightGBM."""
    A = A.copy()
    sessions = np.asarray(sessions)
    rms = np.sqrt((A ** 2).mean(-1))  # (N, 14)
    for s in np.unique(sessions):
        m = sessions == s
        scale = np.median(rms[m & ref_mask], 0) + 1e-6
        A[m] /= scale[None, :, None]
    return A


def euclidean_align(A: np.ndarray, sessions, ref_mask, n_emg: int = 8) -> np.ndarray:
    """Euclidean Alignment (He & Wu 2019) of the EMG channels, per session.

        R_s = mean over the session's reference windows of x x^T / L
        x  <- R_s^{-1/2} x            (symmetric 'ZCA' whitening: channels stay close to the originals)

    Afterwards every session's average spatial covariance is the identity: person-specific loudness AND
    cross-channel structure are removed, the deep-learning counterpart of the Riemannian re-centring used
    for the tree models. Needs only UNLABELED windows (test: the whole file; live: a warm-up buffer).
    Any other channels (IMU, index >= n_emg) get the per-session median-RMS scaling of session_scale()."""
    sessions = np.asarray(sessions)
    ref_mask = np.asarray(ref_mask, bool)
    A = session_scale(A, sessions, ref_mask) if A.shape[1] > n_emg else A.copy()
    E = A[:, :n_emg].astype(np.float64)
    for g in np.unique(sessions):
        i = sessions == g
        r = i & ref_mask
        C = np.einsum("nct,ndt->cd", E[r], E[r]) / (r.sum() * E.shape[-1])
        w, V = np.linalg.eigh(C)
        W = (V / np.sqrt(np.maximum(w, 1e-12 * w.max()))) @ V.T
        E[i] = np.einsum("cd,ndt->nct", W, E[i])
    A[:, :n_emg] = E.astype(np.float32)
    return A


# --------------------------------------------------------------------------- model
class EMGNet(nn.Module):
    """Two-branch CNN.

    EMG branch (inspired by ShallowConvNet for EEG):
        depthwise temporal conv  -> learned band-pass filters per channel
        1x1 spatial conv          -> learned combinations of channels (muscle patterns)
        square -> avg-pool -> log -> learned *log-power* over time (a learned "log-RMS")
        small temporal conv head  -> how power evolves inside the window
    IMU branch: small conv stack on the 6 motion channels.
    Both are pooled (mean + max over time), concatenated, and classified.
    """

    def __init__(self, n_cls=6, filt_per_ch=4, F=64, imu_F=32, drop=0.3):
        super().__init__()
        self.temporal = nn.Conv1d(8, 8 * filt_per_ch, 15, padding=7, groups=8, bias=False)
        self.spatial = nn.Conv1d(8 * filt_per_ch, F, 1, bias=False)
        self.bn = nn.BatchNorm1d(F)
        self.pool = nn.AvgPool1d(25, stride=12)
        self.emg_head = nn.Sequential(
            nn.Conv1d(F, F, 5, padding=2), nn.BatchNorm1d(F), nn.GELU(), nn.Dropout(drop / 2),
            nn.Conv1d(F, F, 5, padding=2), nn.BatchNorm1d(F), nn.GELU(),
        )
        self.imu = nn.Sequential(
            nn.Conv1d(6, imu_F, 7, padding=3), nn.BatchNorm1d(imu_F), nn.GELU(), nn.AvgPool1d(4),
            nn.Conv1d(imu_F, imu_F, 5, padding=2), nn.BatchNorm1d(imu_F), nn.GELU(),
        )
        self.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * F + 2 * imu_F, n_cls))

    def forward(self, x):
        e = self.bn(self.spatial(self.temporal(x[:, :8])))
        p = torch.log(self.pool(e * e) + 1e-4)          # log-power
        h = self.emg_head(p)
        i = self.imu(x[:, 8:])
        z = torch.cat([h.mean(-1), h.amax(-1), i.mean(-1), i.amax(-1)], 1)
        return self.fc(z)


# --------------------------------------------------------------------------- augmentation
@dataclass
class AugCfg:
    crop: int = L_CROP
    amp_sigma: float = 0.15      # per-channel gain jitter (log-normal)
    rot_p: float = 0.0           # prob. of rotating the band by +-1 electrode
    noise: float = 0.05
    frame_sigma: float = 0.0     # random small rotation of the 8-channel space (std of the skew-symmetric generator)


def random_rotations(B: int, sigma: float, device) -> torch.Tensor:
    """B random orthogonal 8x8 matrices near the identity: expm(S), S skew-symmetric with N(0, sigma^2) entries."""
    A = torch.randn(B, 8, 8) * sigma
    return torch.linalg.matrix_exp(A - A.transpose(1, 2)).to(device)


def augment(x: torch.Tensor, cfg: AugCfg) -> torch.Tensor:
    B, C, L = x.shape
    # random time crop (time-shift invariance)
    start = torch.randint(0, L - cfg.crop + 1, (B,), device=x.device)
    idx = (start[:, None] + torch.arange(cfg.crop, device=x.device)[None]).unsqueeze(1).expand(B, C, cfg.crop)
    x = x.gather(2, idx)
    emg, imu = x[:, :8], x[:, 8:]
    # per-channel gain jitter (skin contact / effort differences)
    emg = emg * torch.exp(torch.randn(B, 8, 1, device=x.device) * cfg.amp_sigma)
    # band rotation: shift electrode order by +-1 (band worn rotated on the wrist)
    if cfg.rot_p > 0:
        shift = torch.randint(-1, 2, (B,), device=x.device) * (torch.rand(B, device=x.device) < cfg.rot_p)
        ch = (torch.arange(8, device=x.device)[None] + shift[:, None]) % 8
        emg = emg.gather(1, ch.unsqueeze(-1).expand(B, 8, cfg.crop))
    # frame jitter: the band sits slightly differently on every arm (notebook 10), so mix the channels a little
    if cfg.frame_sigma > 0:
        emg = torch.bmm(random_rotations(B, cfg.frame_sigma, x.device), emg)
    x = torch.cat([emg, imu], 1)
    return x + torch.randn_like(x) * cfg.noise


def center_crop(x: torch.Tensor, crop: int) -> torch.Tensor:
    s = (x.shape[-1] - crop) // 2
    return x[..., s:s + crop]


# --------------------------------------------------------------------------- training
@dataclass
class TrainCfg:
    epochs: int = 30
    batch: int = 256
    lr: float = 3e-3
    wd: float = 1e-2
    label_smoothing: float = 0.05
    aug: AugCfg = field(default_factory=AugCfg)
    seed: int = 0
    model_kw: dict = field(default_factory=dict)
    init: str | None = None          # path to a pretrained state_dict (e.g. EMG encoder pretrained on external data)
    init_skip: tuple = ("fc.", "imu.")  # layers that always start fresh: classifier and IMU branch
    freeze: tuple = ()               # parameter-name prefixes kept fixed (e.g. pretrained EMG layers for a linear probe)
    arch: type | None = None         # network class, built as arch(n_cls=..., **model_kw); None = EMGNet
    schedule: str = "onecycle"       # "onecycle" or "constant" (AuraNet's own recipe)
    aux_weight: float = 1.0          # weight of the auxiliary regression loss when aux targets are given


@torch.no_grad()
def predict(model, X: torch.Tensor, crop: int = L_CROP, bs: int = 2048) -> np.ndarray:
    model.eval()
    out = [torch.softmax(model(center_crop(X[i:i + bs], crop)), 1) for i in range(0, len(X), bs)]
    return torch.cat(out).float().cpu().numpy()


@torch.no_grad()
def predict_adabn(model, X: torch.Tensor, groups, ref_mask=None, crop: int = L_CROP) -> np.ndarray:
    """AdaBN (Li et al. 2016): re-estimate every BatchNorm's mean/variance on each group's own
    UNLABELED windows (one group = one person/session), then predict that group.

    Unsupervised per-person normalisation inside the network. Batch mode: statistics from the
    group's reference windows (default: all of them). Live mode: the same from a warm-up buffer.
    """
    import copy
    groups = np.asarray(groups)
    ref_mask = np.ones(len(groups), bool) if ref_mask is None else np.asarray(ref_mask)
    base = copy.deepcopy(model.state_dict())
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    out = np.zeros((len(groups), model.fc[-1].out_features), np.float32)
    model.eval()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        ref = idx[ref_mask[idx]]
        model.load_state_dict(base)
        for m in bns:                         # cumulative average over one pass of the reference windows
            m.reset_running_stats(); m.momentum = None; m.train()
        model(center_crop(X[torch.as_tensor(ref, device=X.device)], crop))
        for m in bns:
            m.eval()
        xb = center_crop(X[torch.as_tensor(idx, device=X.device)], crop)
        out[idx] = torch.softmax(model(xb), 1).float().cpu().numpy()
    model.load_state_dict(base)
    for m in bns:
        m.momentum = 0.1
    return out


def train_model(Xtr, ytr, cfg: TrainCfg, Xva=None, yva=None, on_epoch=None, n_cls=6,
                progress: bool | str = False, aux: torch.Tensor | None = None):
    """Train one model. Xtr/Xva: torch tensors already on DEVICE; y: numpy int arrays.

    progress: False, True, or a string label -> tqdm bar over epochs showing loss / val F1
              (text bar in a terminal or log file, widget bar in a notebook).
    aux: optional (N, k) float tensor on DEVICE of auxiliary regression targets in [0, 1], NaN where missing
         (e.g. the optical hand pose). The model must then return (logits, aux_logits) for model(x, aux=True);
         the loss adds aux_weight * SmoothL1(sigmoid(aux_logits), target) over the present entries.
    Returns (model, history DataFrame). History has train_loss, val_loss, val_f1
    per epoch. The returned model is the LAST epoch (no peeking at validation).
    """
    from tqdm.auto import tqdm
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    model = (cfg.arch or EMGNet)(n_cls=n_cls, **cfg.model_kw).to(DEVICE)
    if cfg.init:                     # warm start: copy matching pretrained weights (EMG layers only by default)
        own = model.state_dict()
        sd = torch.load(cfg.init, map_location=DEVICE)
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.startswith(cfg.init_skip)}
        model.load_state_dict(sd, strict=False)
    for name, prm in model.named_parameters():
        if cfg.freeze and name.startswith(cfg.freeze):
            prm.requires_grad_(False)
    cnt = np.bincount(ytr, minlength=n_cls)
    w = torch.tensor(len(ytr) / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    steps = int(np.ceil(len(ytr) / cfg.batch))
    if cfg.schedule == "constant":
        sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=0)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps, pct_start=0.2)
    ytr_t = torch.as_tensor(ytr, device=DEVICE)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    hist = []
    bar = tqdm(range(cfg.epochs), desc=progress if isinstance(progress, str) else "epochs",
               disable=not progress, leave=True, dynamic_ncols=True)
    for ep in bar:
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ytr), generator=g).to(DEVICE)
        tot = 0.0
        for b in range(steps):
            ib = perm[b * cfg.batch:(b + 1) * cfg.batch]
            xb = augment(Xtr[ib], cfg.aug)
            if aux is None:
                loss = loss_fn(model(xb), ytr_t[ib])
            else:
                logits, a = model(xb, aux=True)
                t = aux[ib]
                ok = ~torch.isnan(t)
                loss = loss_fn(logits, ytr_t[ib])
                if ok.any():
                    loss = loss + cfg.aux_weight * Fn.smooth_l1_loss(torch.sigmoid(a)[ok], t[ok], beta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.detach() * len(ib)
        row = {"epoch": ep + 1, "train_loss": (tot / len(ytr)).item(), "lr": sched.get_last_lr()[0]}
        if Xva is not None:
            p = predict(model, Xva, cfg.aug.crop)
            row["val_loss"] = Fn.nll_loss(torch.log(torch.as_tensor(p) + 1e-9), torch.as_tensor(yva)).item()
            row["val_f1"] = f1_score(yva, p.argmax(1), average="macro")
        row["sec"] = time.time() - t0
        hist.append(row)
        bar.set_postfix({k: round(v, 3) for k, v in row.items() if k in ("train_loss", "val_loss", "val_f1")}
                        | {"lr": f"{row['lr']:.1e}"})
        if on_epoch:
            on_epoch(pd.DataFrame(hist))
    return model, pd.DataFrame(hist)


def to_device(A: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(A, dtype=torch.float32, device=DEVICE)
