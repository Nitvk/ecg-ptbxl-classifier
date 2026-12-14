"""The five report figures. Every one is saved at 200 DPI.

fig1  what the filters actually do, on a record the annotators flagged for baseline drift
fig2  the R-peak detector's output and the resulting beat-to-beat interval series
fig3  detected heart rate against the cardiologists' own rhythm statements (detector validation)
fig4  ROC and precision-recall curves for all three models on the held-out test fold
fig5  the CNN's learning curve and its test-set confusion matrix
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

DPI = 200
INK = "#1b1b1b"
ACCENT = "#c1292e"
MUTED = "#8a8a8a"
PALETTE = ["#2b6cb0", "#c1292e", "#2f855a"]


def _tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_preprocessing(raw: np.ndarray, filtered: np.ndarray, fs: int, out: Path, ecg_id: int):
    """Raw against filtered for three leads, plus the spectrum that justifies the corners."""
    t = np.arange(raw.shape[1]) / fs
    leads = {"II": 1, "V2": 7, "V5": 10}
    fig, axes = plt.subplots(4, 1, figsize=(9, 8.5),
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.15]})
    for ax, (name, idx) in zip(axes[:3], leads.items()):
        ax.plot(t, raw[idx], color=MUTED, linewidth=0.8, label="raw")
        ax.plot(t, filtered[idx], color=ACCENT, linewidth=0.9, label="filtered")
        ax.set_ylabel(f"lead {name}\n(mV)", fontsize=9, color=INK)
        _tidy(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    axes[0].set_title(f"Baseline-wander removal, record {ecg_id} (flagged for baseline drift)",
                      fontsize=12, color=INK, pad=8)
    axes[2].set_xlabel("time (s)", fontsize=9, color=INK)

    ax = axes[3]
    from scipy import signal as sg
    for sig, lab, col in ((raw[1], "raw", MUTED), (filtered[1], "filtered", ACCENT)):
        f, p = sg.welch(sig, fs=fs, nperseg=512)
        ax.semilogy(f, np.maximum(p, 1e-12), color=col, linewidth=1.1, label=lab)
    ax.axvline(0.5, color="#2b6cb0", linestyle="--", linewidth=1,
               label="0.5 Hz high-pass")
    ax.axvline(40, color="#2f855a", linestyle="--", linewidth=1, label="40 Hz low-pass")
    ax.set_xlabel("frequency (Hz)", fontsize=9, color=INK)
    ax.set_ylabel("power (mV²/Hz)", fontsize=9, color=INK)
    ax.set_title("Lead II spectrum: the wander lives below 0.5 Hz", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_r_peaks(lead: np.ndarray, peaks: np.ndarray, fs: int, out: Path, ecg_id: int,
                lead_name: str):
    """The detector's beats on the strip, and the interval series it produces."""
    t = np.arange(len(lead)) / fs
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(t, lead, color=INK, linewidth=0.9)
    if len(peaks):
        idx = np.clip(np.round(peaks).astype(int), 0, len(lead) - 1)
        axes[0].plot(peaks / fs, lead[idx], "o", color=ACCENT, markersize=5,
                     label=f"{len(peaks)} detected R peaks")
        axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel(f"lead {lead_name} (normalised)", fontsize=9, color=INK)
    axes[0].set_title(f"QRS detection, record {ecg_id} — Pan-Tompkins with search-back",
                      fontsize=12, color=INK, pad=8)
    _tidy(axes[0])

    if len(peaks) > 2:
        rr = np.diff(peaks) / fs * 1000
        axes[1].plot(peaks[1:] / fs, rr, "-o", color="#2b6cb0", markersize=4, linewidth=1)
        axes[1].axhline(rr.mean(), color=MUTED, linestyle="--", linewidth=1,
                        label=f"mean {rr.mean():.0f} ms ({60000 / rr.mean():.0f} bpm)")
        axes[1].legend(frameon=False, fontsize=9)
        axes[1].set_ylabel("RR interval (ms)", fontsize=9, color=INK)
    axes[1].set_xlabel("time (s)", fontsize=9, color=INK)
    _tidy(axes[1])
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_hr_validation(groups: dict, out: Path):
    """Detected heart rate grouped by the record's own rhythm statement.

    The detector was never shown these labels, so agreement here is independent evidence that it
    measures rate correctly: bradycardia records should fall below 60 bpm, tachycardia above 100.
    """
    order = [k for k in ("SBRAD", "SR", "SARRH", "STACH", "AFIB", "AFLT")
             if k in groups and len(groups[k]) >= 10]
    data = [groups[k] for k in order]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bp = ax.boxplot(data, labels=[f"{k}\n(n={len(groups[k])})" for k in order],
                    patch_artist=True, widths=0.6, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#dce6f2")
        patch.set_edgecolor(INK)
    for whisker in bp["whiskers"] + bp["caps"]:
        whisker.set_color(INK)
    for median in bp["medians"]:
        median.set_color(ACCENT)
        median.set_linewidth(1.8)
    ax.axhline(60, color="#2f855a", linestyle="--", linewidth=1)
    ax.axhline(100, color="#2f855a", linestyle="--", linewidth=1)
    ax.text(len(order) + 0.45, 60, " 60 bpm", fontsize=8, color="#2f855a", va="center")
    ax.text(len(order) + 0.45, 100, " 100 bpm", fontsize=8, color="#2f855a", va="center")
    ax.set_ylabel("heart rate measured by our detector (bpm)", fontsize=9, color=INK)
    ax.set_title("Detector validation: measured rate against the cardiologists' rhythm statement",
                 fontsize=12, color=INK, pad=8)
    ax.set_ylim(20, 180)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_roc_pr(curves: dict, y_true: np.ndarray, out: Path):
    """ROC and precision-recall for every model, on the held-out test fold."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for (name, (probs, auc, ap)), col in zip(curves.items(), PALETTE):
        fpr, tpr, _ = roc_curve(y_true, probs)
        axes[0].plot(fpr, tpr, color=col, linewidth=1.5, label=f"{name} (AUC {auc:.3f})")
        prec, rec, _ = precision_recall_curve(y_true, probs)
        axes[1].plot(rec, prec, color=col, linewidth=1.5, label=f"{name} (AP {ap:.3f})")
    axes[0].plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="chance")
    axes[0].set_xlabel("false positive rate (1 − specificity)", fontsize=9, color=INK)
    axes[0].set_ylabel("true positive rate (sensitivity)", fontsize=9, color=INK)
    axes[0].set_title("ROC — test fold 10", fontsize=11, color=INK)
    base = float(y_true.mean())
    axes[1].axhline(base, color=MUTED, linestyle="--", linewidth=1,
                    label=f"prevalence {base:.3f}")
    axes[1].set_xlabel("recall", fontsize=9, color=INK)
    axes[1].set_ylabel("precision", fontsize=9, color=INK)
    axes[1].set_title("Precision-recall — test fold 10", fontsize=11, color=INK)
    # Both legends go lower-left: in the PR panel, lower-right is where the prevalence line and
    # the curve tails meet, and a legend there sits on top of them.
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        _tidy(ax)
    axes[1].set_ylim(bottom=min(0.55, base - 0.03))
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig_training(history: list, y_true: np.ndarray, y_pred: np.ndarray, threshold: float,
                 out: Path):
    """Learning curve beside the confusion matrix at the chosen operating point."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ep = [h["epoch"] for h in history]
    ax2 = axes[0].twinx()
    axes[0].plot(ep, [h["train_loss"] for h in history], color=MUTED, linewidth=1.4,
                 label="training loss")
    ax2.plot(ep, [h["val_auc"] for h in history], color=ACCENT, linewidth=1.6,
             label="validation ROC-AUC")
    best = int(np.argmax([h["val_auc"] for h in history]))
    ax2.plot(ep[best], history[best]["val_auc"], "o", color=ACCENT, markersize=7)
    ax2.annotate(f"best epoch {ep[best]}\n{history[best]['val_auc']:.4f}",
                 (ep[best], history[best]["val_auc"]), textcoords="offset points",
                 xytext=(8, -18), fontsize=8, color=ACCENT)
    axes[0].set_xlabel("epoch", fontsize=9, color=INK)
    axes[0].set_ylabel("training loss", fontsize=9, color=MUTED)
    ax2.set_ylabel("validation ROC-AUC", fontsize=9, color=ACCENT)
    axes[0].set_title("1D CNN learning curve", fontsize=11, color=INK)
    _tidy(axes[0])
    ax2.spines["top"].set_visible(False)

    cm = confusion_matrix(y_true, (y_pred >= threshold).astype(int))
    ax = axes[1]
    ax.imshow(cm, cmap="Blues", vmin=0)
    labels = ["normal", "abnormal"]
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]}\n{share:.1%}", ha="center", va="center", fontsize=11,
                    color="white" if share > 0.5 else INK)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted", fontsize=9, color=INK)
    ax.set_ylabel("true", fontsize=9, color=INK)
    ax.set_title(f"CNN confusion matrix (threshold {threshold:.2f})", fontsize=11, color=INK)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
