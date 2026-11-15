"""Supervised multi-dataset pretraining of EMGNet's EMG layers on external data (exp011, notebook 07).

Each external dataset keeps its own label set: the network has one block of outputs per dataset
and the loss only compares logits inside the sample's own block. This avoids a lossy mapping
between, e.g., EPN's "pinch" and GRABMyo's "thumb and index finger opposition". The shared
layers then have to learn what all datasets have in common. The IMU input is zero (external
data has no compatible IMU), so only the EMG layers carry over to our task.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from tqdm.auto import tqdm

from .nn import DEVICE, AugCfg, EMGNet, augment, center_crop


class ExternalSet:
    """External windows on the GPU: A (N, 8, L) fp16, per-dataset labels, dataset index per window."""

    def __init__(self, A: np.ndarray, y_local: np.ndarray, dataset: np.ndarray, classes_per_dataset: list[int]):
        self.A = torch.as_tensor(A, dtype=torch.float16).to(DEVICE)
        self.dataset = np.asarray(dataset)
        offsets = np.r_[0, np.cumsum(classes_per_dataset)[:-1]]
        self.offsets = offsets
        self.n_cls = int(np.sum(classes_per_dataset))
        self.y = torch.as_tensor(np.asarray(y_local) + offsets[self.dataset], device=DEVICE)   # global class index
        self.d = torch.as_tensor(self.dataset, device=DEVICE)
        self.block = torch.zeros(len(classes_per_dataset), self.n_cls, dtype=torch.bool, device=DEVICE)
        for k, (o, n) in enumerate(zip(offsets, classes_per_dataset)):
            self.block[k, o:o + n] = True

    def x(self, ib: torch.Tensor) -> torch.Tensor:
        e = self.A[ib].float()
        return torch.cat([e, torch.zeros(len(e), 6, e.shape[2], device=DEVICE)], 1)     # + zero IMU channels


@torch.no_grad()
def accuracy_by_dataset(model, ds: ExternalSet, idx: np.ndarray, crop: int = 288) -> list[float]:
    model.eval()
    acc = []
    for k in range(ds.block.shape[0]):
        ii = idx[ds.dataset[idx] == k]
        hit = 0
        for a in range(0, len(ii), 4096):
            jb = torch.as_tensor(ii[a:a + 4096], device=DEVICE)
            lg = model(center_crop(ds.x(jb), crop))[:, ds.block[k]]
            hit += (lg.argmax(1) == ds.y[jb] - int(ds.offsets[k])).sum().item()
        acc.append(hit / max(len(ii), 1))
    return acc


def pretrain(ds: ExternalSet, train_idx: np.ndarray, val_idx: np.ndarray, model_kw: dict, epochs: int = 8,
             batch: int = 512, lr: float = 3e-3, rot_p: float = 0.3, seed: int = 0, progress: bool | str = True,
             on_epoch=None, arch: type | None = None, aug: AugCfg | None = None):
    """Returns (model, history). history: one row per epoch with the training loss and the accuracy on
    held-out PEOPLE for each dataset (inside that dataset's own classes). arch: network class (default EMGNet)."""
    torch.manual_seed(seed)
    model = (arch or EMGNet)(n_cls=ds.n_cls, **model_kw).to(DEVICE)
    aug = aug or AugCfg(rot_p=rot_p)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = math.ceil(len(train_idx) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.2)
    idx_gpu = torch.as_tensor(train_idx, device=DEVICE)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = idx_gpu[torch.randperm(len(train_idx), device=DEVICE)]
        tot = torch.zeros((), device=DEVICE)
        bar = tqdm(range(steps), desc=f"{progress if isinstance(progress, str) else 'pretrain'} epoch {ep + 1}/{epochs}",
                   disable=not progress, leave=False, mininterval=2)
        for b in bar:
            ib = perm[b * batch:(b + 1) * batch]
            logits = model(augment(ds.x(ib), aug)).masked_fill(~ds.block[ds.d[ib]], -1e4)
            loss = Fn.cross_entropy(logits, ds.y[ib])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(ib)
        acc = accuracy_by_dataset(model, ds, val_idx)
        hist.append({"epoch": ep + 1, "loss": tot.item() / len(train_idx), **{f"acc_{k}": a for k, a in enumerate(acc)}})
        if on_epoch:
            on_epoch(pd.DataFrame(hist))
    return model, pd.DataFrame(hist)
