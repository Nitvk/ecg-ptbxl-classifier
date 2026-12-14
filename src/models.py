"""The 1D CNN, plus the training loop.

A 12-lead, 10-second, 100 Hz recording is a (12, 1000) array: twelve channels of time series.
That is the same shape as a short piece of multi-channel audio, so the architecture is the audio
one — stacked 1D convolutions with batch norm, residual connections and global pooling — rather
than anything borrowed from image models.

Why residual blocks: the useful evidence sits at two very different time scales. QRS morphology
is tens of milliseconds; rhythm irregularity plays out over the full ten seconds. Residual
connections let early fine-grained features survive to the classifier instead of being washed out
by successive pooling.

Global *average* pooling over time, not flattening, is deliberate. It makes the network
translation-invariant along time, which is what we want: an abnormality matters wherever in the
strip it appears, and the ten-second window starts at an arbitrary point in the cardiac cycle.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score


class ResidualBlock1d(nn.Module):
    """Two convolutions with a skip connection; halves the time axis when stride=2."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 7, stride: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)
        # Projection only where shape changes, so the identity path stays cheap.
        self.skip = (nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                                   nn.BatchNorm1d(c_out))
                     if (stride != 1 or c_in != c_out) else nn.Identity())

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class ECGNet(nn.Module):
    """12 leads -> 1 logit (probability the ECG is abnormal)."""

    def __init__(self, n_leads: int = 12, widths=(64, 128, 192, 256), dropout: float = 0.3):
        super().__init__()
        # A wide first kernel (15 samples = 150 ms) spans a whole QRS complex at 100 Hz.
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], 15, padding=7, bias=False),
            nn.BatchNorm1d(widths[0]), nn.ReLU(inplace=True), nn.MaxPool1d(2),
        )
        blocks, c_in = [], widths[0]
        for c_out in widths:
            blocks.append(ResidualBlock1d(c_in, c_out, stride=2))
            blocks.append(ResidualBlock1d(c_out, c_out))
            c_in = c_out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(c_in, 1),
        )

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():        # Apple silicon GPU
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _loader(x: np.ndarray, y: np.ndarray, batch: int, shuffle: bool):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(np.ascontiguousarray(x)),
                                        torch.from_numpy(y.astype(np.float32)))
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        chunk = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).to(device)
        out.append(torch.sigmoid(model(chunk)).float().cpu().numpy())
    return np.concatenate(out)


def train_cnn(x_tr, y_tr, x_va, y_va, *, epochs=30, batch=128, lr=1e-3, patience=6,
              seed=0, log=print):
    """Train with early stopping on validation ROC-AUC; returns (model, history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = pick_device()
    log(f"  device: {device}")

    model = ECGNet().to(device)
    # Mild class imbalance (~56% abnormal): weight the positive class by its inverse frequency so
    # the loss does not simply learn the base rate.
    pos_weight = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())],
                              dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=max(1, int(np.ceil(len(x_tr) / batch))))

    loader = _loader(x_tr, y_tr, batch, shuffle=True)
    history, best, best_state, bad = [], -np.inf, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # steadies early epochs
            opt.step()
            sched.step()
            total += loss.detach().item() * len(xb)   # .detach(): float() on a grad tensor warns

        p_va = predict(model, x_va, device)
        auc = roc_auc_score(y_va, p_va)
        ap = average_precision_score(y_va, p_va)
        history.append({"epoch": epoch, "train_loss": total / len(x_tr),
                        "val_auc": float(auc), "val_ap": float(ap),
                        "seconds": round(time.time() - t0, 1)})
        log(f"  epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  "
            f"val ROC-AUC {auc:.4f}  val PR-AUC {ap:.4f}  ({history[-1]['seconds']}s)")

        if auc > best + 1e-5:
            best, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"  no validation gain for {patience} epochs; stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)       # report the best epoch, not the last
    log(f"  best validation ROC-AUC {best:.4f}")
    return model, history, device
