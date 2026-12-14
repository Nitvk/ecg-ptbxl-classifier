"""Rebuild the result figures from the trained model and the cached arrays — no retraining.

    python scripts/refresh_figures.py

Loads `results/ecgnet.pt`, refits the two seeded feature models (seconds), writes every model's
test-set probability to `results/test_predictions.csv`, and redraws fig4 and fig5. Useful when a
figure needs a cosmetic change and rerunning six minutes of training to get it would be absurd.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
import figures  # noqa: E402
import models  # noqa: E402
import ptbxl_data as pdata  # noqa: E402
import signal_processing as sp  # noqa: E402

SEED = 7


def main() -> int:
    warnings.filterwarnings("ignore", message=".*encountered in matmul.*",
                            category=RuntimeWarning)
    R = json.loads((ROOT / "results" / "results.json").read_text())
    root = pdata.find_root(ROOT / "data" / "raw")
    meta = pdata.load_metadata(root, {})
    idx = pdata.split_indices(meta)
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv", index_col=0)
    X = np.load(ROOT / "data" / "processed" / "signals_filtered.npy", mmap_mode="r")
    cols = [c for c in sp.FEATURE_NAMES if c != "detect_lead"]
    Fm, y = feats[cols].values.astype(np.float64), meta.label.values
    tr, te = idx["train"], idx["test"]

    preds = {}
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=2000, class_weight="balanced",
                                          random_state=SEED)).fit(Fm[tr], y[tr])
    preds["Logistic regression (HR features)"] = lr.predict_proba(Fm[te])[:, 1]
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1,
                                              class_weight="balanced_subsample",
                                              random_state=SEED)).fit(Fm[tr], y[tr])
    preds["Random forest (HR features)"] = rf.predict_proba(Fm[te])[:, 1]

    device = models.pick_device()
    net = models.ECGNet().to(device)
    net.load_state_dict(torch.load(ROOT / "results" / "ecgnet.pt", map_location=device))
    preds["1D CNN (raw 12-lead)"] = models.predict(net, np.asarray(X[te]), device)

    # Confirm the reloaded model reproduces the reported score before anything is redrawn.
    from sklearn.metrics import average_precision_score, roc_auc_score
    reported = R["models"]["cnn_waveform"]["roc_auc"]
    got = round(float(roc_auc_score(y[te], preds["1D CNN (raw 12-lead)"])), 4)
    assert abs(got - reported) < 1e-3, f"reloaded CNN scores {got}, results.json says {reported}"
    print(f"  reloaded CNN reproduces test ROC-AUC {got} (results.json: {reported})")

    pd.DataFrame({"ecg_id": meta.index.values[te], "label": y[te],
                  **{k: v for k, v in preds.items()}}).to_csv(
        ROOT / "results" / "test_predictions.csv", index=False)

    curves = {k: (v, round(float(roc_auc_score(y[te], v)), 4),
                  round(float(average_precision_score(y[te], v)), 4)) for k, v in preds.items()}
    figures.fig_roc_pr(curves, y[te], ROOT / "figures" / "fig4_roc_curves.png")
    figures.fig_training(R["models"]["cnn_waveform"]["history"], y[te],
                         preds["1D CNN (raw 12-lead)"],
                         R["models"]["cnn_waveform"]["threshold"],
                         ROOT / "figures" / "fig5_training_confusion.png")
    print("  fig4 and fig5 redrawn; results/test_predictions.csv written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
