"""AuraNet, the host's baseline network (PiEEG), and our extensions of it.

Source: https://huggingface.co/pieeg/Aura_Net, commit 811ddf6 (2026-10-29), MIT license. The repository publishes
architecture and training code only, no trained weights. It is vendored unchanged in third_party/aura_net/ and
the original class is imported from there.

AuraNet is EEGNet (Lawhern et al. 2018) sized for 8 EMG channels, input (batch, 250 samples, 8 channels):
    temporal conv 1 x 64, 8 filters      learned band-pass filters, shared by all channels
    depthwise spatial conv 8 x 1, x2     2 channel mixtures per temporal filter (16 "virtual electrodes")
    ELU, avg-pool /4, separable conv 1 x 16, ELU, avg-pool /8
    flatten, linear                      6 classes
About 1.9k parameters, EMG only, class order rest, fist, open, PINCH, POINT, thumb-up (ours swaps point and pinch;
every model here is trained on our labels, so only loading AuraNet's own weights would need the swap).

AuraNetPlus keeps that trunk with the same layer names and adds, each switchable:
    F1, D      more temporal filters / more mixtures per filter
    pool       "flatten" (original: WHEN in the window something happens) or "global" (mean + max over time)
    logpower   log of the mean power of each of the F1*D mixtures over the window (the CSP / covariance view)
    imu        EMGNet's IMU branch (AuraNet ignores the IMU)
    n_pose     AuraNet's second head (hand pose from the optical tracker), trained jointly as an auxiliary target
Inputs follow our convention (batch, channels, time): EMG = channels 0-7, IMU = 8-13.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from joblib import Parallel, delayed

from third_party.aura_net.aura_pipeline.model import AuraNet
from third_party.aura_net.aura_pipeline.signal import causal_filter, design_sos

from .data import WIN_S, guided_segments
from .nn import L_CROP
from .preprocess import FS

AURA_CLASSES = ["rest", "fist", "open", "pinch", "point", "thumb-up"]
# third_party/aura_net/config.yaml: the causal filter AuraNet's pipeline applies before the network
SHIPPED_FILTER = dict(bandpass_hz=(20, 120), bandpass_order=4, notch_mains_hz=50, notch_harmonic_hz=100, notch_q=30)
SHIPPED_LEN = 250                                   # 1 s at 250 Hz
POSE = ["thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up"]


# --------------------------------------------------------------------------- networks
class AuraNetOriginal(nn.Module):
    """The published AuraNet, unchanged, behind our input convention: (batch, >= 8 channels, time) -> logits."""

    def __init__(self, n_cls: int = 6, n_samples: int = SHIPPED_LEN, dropout: float = 0.3):
        super().__init__()
        self.net = AuraNet(n_classes=n_cls, n_channels=8, n_samples=n_samples, dropout=dropout)

    def forward(self, x):
        return self.net(x[:, :8].transpose(1, 2))


class AuraNetPlus(nn.Module):
    def __init__(self, n_cls: int = 6, n_samples: int = L_CROP, F1: int = 8, D: int = 2, kern: int = 64,
                 pool: str = "flatten", logpower: bool = False, imu: bool = False, imu_F: int = 32,
                 n_pose: int = 0, dropout: float = 0.3):
        super().__init__()
        F2 = F1 * D
        self.pool_mode, self.logpower = pool, logpower
        self.temporal = nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.spatial = nn.Conv2d(F1, F2, (8, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F2)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.sep_dw = nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False)
        self.sep_pw = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        self.imu = nn.Sequential(
            nn.Conv1d(6, imu_F, 7, padding=3), nn.BatchNorm1d(imu_F), nn.GELU(), nn.AvgPool1d(4),
            nn.Conv1d(imu_F, imu_F, 5, padding=2), nn.BatchNorm1d(imu_F), nn.GELU(),
        ) if imu else None
        n_feat = self._probe(n_samples)
        self.head = nn.Linear(n_feat, n_cls)
        self.pose = nn.Linear(n_feat, n_pose) if n_pose else None

    def _probe(self, n_samples: int) -> int:
        was = self.training
        self.eval()
        with torch.no_grad():
            n = self.features(torch.zeros(2, 14, n_samples)).shape[1]
        self.train(was)
        return n

    def mixtures(self, x):
        """(batch, F1*D, time): the band-passed, spatially mixed EMG (the 'virtual electrodes')."""
        # self.temporal as unfold + matmul: identical output, 11x faster than Conv2d's backward pass on MPS
        k = self.temporal.kernel_size[1]
        win = Fn.pad(x[:, :8], (k // 2, k // 2)).unfold(-1, k, 1)
        e = self.bn1((win @ self.temporal.weight.view(-1, k).T).permute(0, 3, 1, 2))
        return self.bn2(self.spatial(e)).squeeze(2)

    def features(self, x):
        h = self.mixtures(x)
        a = self.drop1(self.pool1(Fn.elu(h).unsqueeze(2)))
        a = self.drop2(self.pool2(Fn.elu(self.bn3(self.sep_pw(self.sep_dw(a)))))).squeeze(2)
        z = [a.flatten(1)] if self.pool_mode == "flatten" else [a.mean(-1), a.amax(-1)]
        if self.logpower:
            z.append(torch.log((h * h).mean(-1) + 1e-4))
        if self.imu is not None:
            i = self.imu(x[:, 8:14])
            z += [i.mean(-1), i.amax(-1)]
        return torch.cat(z, 1)

    def forward(self, x, aux: bool = False):
        z = self.features(x)
        return (self.head(z), self.pose(z)) if aux else self.head(z)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- AuraNet's own preprocessing
def _shipped_chunk(xs, L):
    sos = design_sos(FS, SHIPPED_FILTER)
    out = np.zeros((len(xs), 8, L), np.float32)
    for i, x in enumerate(xs):
        z = causal_filter(np.asarray(x[:, :8], np.float32), sos)[-L:].T
        out[i, :, L - z.shape[1]:] = z
    return out


def prepare_shipped(X: list[np.ndarray], L: int = SHIPPED_LEN, n_jobs: int = -1) -> np.ndarray:
    """AuraNet's preprocessing on our 1.4 s windows -> (N, 8, L): its causal band-pass 20-120 Hz, band-stop
    45-55 Hz and 100 Hz notch (third_party signal.py with the config.yaml values), then the LAST 1 s, so the filter
    has run 0.4 s before the kept part (on continuous recordings AuraNet drops a 0.5 s warm-up)."""
    chunks = np.array_split(np.arange(len(X)), 64)
    parts = Parallel(n_jobs=n_jobs)(delayed(_shipped_chunk)([X[i] for i in c], L) for c in chunks if len(c))
    return np.concatenate(parts)


def robust_scale(A: np.ndarray, sessions, ref_mask) -> np.ndarray:
    """AuraNet's per-channel scale median(|x|) / 0.6745 (a robust standard deviation), one per recording,
    from the recording's reference windows (test file: all of its windows)."""
    A = A.copy()
    sessions, ref_mask = np.asarray(sessions), np.asarray(ref_mask, bool)
    for g in np.unique(sessions):
        i = sessions == g
        sc = np.median(np.abs(A[i & ref_mask]), axis=(0, 2)) / 0.6745
        sc[sc < 1e-6] = 1.0
        A[i] /= sc[None, :, None]
    return A


# --------------------------------------------------------------------------- pose targets (train only)
def pose_targets(tr: pd.DataFrame, m: pd.DataFrame, cols=POSE, min_present: float = 0.5,
                 min_conf: float = 0.3) -> np.ndarray:
    """(N, len(cols)) hand pose per training window from the optical tracker, in [0, 1]: median over the window's
    rows where the hand was tracked. NaN when fewer than half the rows are tracked or their median confidence is
    below min_conf (AuraNet's pose_min_conf). A training target only, never an input (the test set has no camera).
    Window rows are found exactly as in data.make_train_windows."""
    seg = guided_segments(tr).set_index("seg_id")
    st, en, t0 = seg.start.to_numpy(), seg.end.to_numpy(), seg.t0.to_numpy()
    pos = {sid: k for k, sid in enumerate(seg.index)}
    t = tr.t.to_numpy()
    K = tr[cols].to_numpy(np.float64)
    tracked = (tr.optical_present.fillna(0).to_numpy() > 0.5) & np.isfinite(K).all(1)
    conf = tr.optical_conf.fillna(0).to_numpy()
    out = np.full((len(m), len(cols)), np.nan, np.float32)
    for j, (sid, off) in enumerate(zip(m.seg_id.values, m.offset.values)):
        k = pos[sid]
        ts = t[st[k]:en[k]]
        a = st[k] + np.searchsorted(ts, t0[k] + off, "left")
        b = st[k] + np.searchsorted(ts, t0[k] + off + WIN_S, "right")
        ok = tracked[a:b]
        if ok.mean() >= min_present and np.median(conf[a:b][ok]) >= min_conf:
            out[j] = np.median(K[a:b][ok], 0)
    return out
