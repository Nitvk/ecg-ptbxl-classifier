"""End-to-end PTB-XL pipeline: filter, extract features, train three models, write the report.

    python train.py --data data/raw

Stages
  1  metadata and labels (normal vs abnormal), with the official patient-stratified folds
  2  signal conditioning: 0.5-40 Hz zero-phase filtering, robust per-record scaling
  3  QRS detection and heart-rate / variability features
  4  detector validation against the cardiologists' rhythm statements
  5  three models: logistic regression and random forest on features, 1D CNN on raw waveforms
  6  figures, results.json and metrics_table.csv

Everything is seeded and cached, so a second run reproduces the first exactly and skips the
expensive stages.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent / "src"))
import figures  # noqa: E402
import models  # noqa: E402
import ptbxl_data as pdata  # noqa: E402
import signal_processing as sp  # noqa: E402

SEED = 7
ROOT = Path(__file__).parent
# Output locations; --work moves all three, which keeps a smoke run on synthetic data from
# overwriting the caches and figures of a real run.
FIG = ROOT / "figures"
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
# Features the tree and the linear model both see. detect_lead is excluded: it records which lead
# the detector fell back to, which is a property of our code, not of the patient.
FEATURE_COLS = [c for c in sp.FEATURE_NAMES if c != "detect_lead"]


def log_section(title: str):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


@contextlib.contextmanager
def quiet_accelerate():
    """Silence numpy's spurious matmul warnings on Apple's Accelerate BLAS.

    On numpy 2.0.2 + Accelerate (arm64 macOS), `X @ w` raises "overflow / divide by zero /
    invalid value encountered in matmul" even when every input and output is finite and small:
    the vectorised kernel sets FPU exception flags on lanes that are masked out, and numpy
    reports the flags. Verified directly — the same call on finite N(0,1) inputs raises three
    such warnings and returns a result identical to einsum within 1.8e-15.

    Only these three messages are filtered, and callers assert their outputs are finite, so a
    genuine numerical failure is still caught rather than hidden.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul.*",
                                category=RuntimeWarning)
        yield


def finite(name: str, p: np.ndarray) -> np.ndarray:
    """Guard the predictions the suppressed warnings would otherwise have hinted at."""
    assert np.isfinite(p).all(), f"{name}: non-finite predictions"
    assert ((p >= 0) & (p <= 1)).all(), f"{name}: probabilities outside [0, 1]"
    return p


def metrics_at(y, p, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "sensitivity": round(float(recall_score(y, pred)), 4),
        "specificity": round(tn / max(1, tn + fp), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "accuracy": round(float((pred == y).mean()), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "threshold": round(float(threshold), 4),
    }


def youden_threshold(y, p) -> float:
    """Operating point that maximises sensitivity + specificity - 1, chosen on validation only."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"),
                    help="directory holding the extracted PTB-XL release")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--rebuild", action="store_true", help="ignore cached arrays")
    ap.add_argument("--work", default=None,
                    help="write processed/, figures/ and results/ under this directory instead")
    args = ap.parse_args()

    global FIG, RES, PROC
    if args.work:
        work = Path(args.work)
        FIG, RES, PROC = work / "figures", work / "results", work / "processed"

    t_start = time.time()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    for d in (FIG, RES, PROC):
        d.mkdir(parents=True, exist_ok=True)
    R: dict = {"seed": SEED, "python": platform.python_version(), "torch": torch.__version__}

    # ---------------------------------------------------------------- 1 labels and folds
    log_section("1  Records, labels and folds")
    root = pdata.find_root(Path(args.data))
    print(f"  dataset: {root}")
    meta = pdata.load_metadata(root, R)
    print(f"  {R['records_in_database']} records in the database; dropped "
          f"{R['dropped_no_diagnostic_statement']} with no diagnostic statement")
    print(f"  {R['records_used']} records from {R['n_patients']} patients used")
    print(f"  class balance: {R['class_balance']['normal']} normal / "
          f"{R['class_balance']['abnormal']} abnormal "
          f"({R['class_balance']['abnormal_fraction']:.1%} abnormal)")
    print(f"  diagnostic superclasses present: {R['superclass_counts']}")

    idx = pdata.split_indices(meta)
    R["splits"] = {k: {"n": int(len(v)),
                       "abnormal_fraction": round(float(meta.label.values[v].mean()), 4)}
                   for k, v in idx.items()}
    print(f"  folds 1-8 train ({len(idx['train'])}), 9 validation ({len(idx['val'])}), "
          f"10 test ({len(idx['test'])}); patient-disjoint (asserted)")

    # ---------------------------------------------------------------- 2 signal conditioning
    log_section("2  Signal conditioning")
    raw_cache = PROC / "signals_raw.npy"
    if args.rebuild and raw_cache.exists():
        raw_cache.unlink()
    print("  reading waveforms (first run only; cached afterwards)")
    raw = pdata.load_signals(root, meta, raw_cache)

    filt_cache = PROC / "signals_filtered.npy"
    if args.rebuild and filt_cache.exists():
        filt_cache.unlink()
    if filt_cache.exists():
        X = np.load(filt_cache, mmap_mode="r")
        print(f"  using cached filtered signals {X.shape}")
    else:
        print(f"  filtering {len(raw)} records: {sp.HP_HZ} Hz high-pass, {sp.LP_HZ} Hz low-pass, "
              "zero-phase; then robust per-record scaling")
        X = np.empty_like(np.asarray(raw))
        step = 2000
        for i in range(0, len(raw), step):
            block = np.asarray(raw[i:i + step], dtype=np.float32)
            X[i:i + step] = sp.robust_scale(sp.filter_ecg(block))
            print(f"    {min(i + step, len(raw))}/{len(raw)}")
        np.save(filt_cache, X)
    R["preprocessing"] = {"highpass_hz": sp.HP_HZ, "lowpass_hz": sp.LP_HZ,
                          "filter": "zero-phase Butterworth (sosfiltfilt)",
                          "notch": "none — 100 Hz sampling puts 50 Hz mains at Nyquist",
                          "scaling": "per-lead median removed, record-wide IQR divisor"}

    # ---------------------------------------------------------------- 3 features
    log_section("3  QRS detection and heart-rate features")
    feat_cache = PROC / "features.csv"
    if feat_cache.exists() and not args.rebuild:
        feats = pd.read_csv(feat_cache, index_col=0)
        print(f"  using cached features {feats.shape}")
    else:
        print(f"  detecting R peaks in {len(X)} records (lead II, falling back to I then V5)")
        rows = []
        for i in range(len(X)):
            rec = np.asarray(X[i])
            peaks, lead_idx = sp.detect_best_lead(rec)
            rows.append(sp.hrv_features(peaks, rec, lead_idx, np.asarray(raw[i])[lead_idx]))
            if (i + 1) % 5000 == 0:
                print(f"    {i + 1}/{len(X)}")
        feats = pd.DataFrame(rows, index=meta.index)
        feats.to_csv(feat_cache)
    no_rate = int(feats.hr_mean.isna().sum())
    print(f"  heart rate measured in {len(feats) - no_rate}/{len(feats)} records "
          f"({no_rate} too noisy or too few beats)")
    print(f"  median detected rate {feats.hr_mean.median():.1f} bpm "
          f"(IQR {feats.hr_mean.quantile(.25):.1f}-{feats.hr_mean.quantile(.75):.1f})")
    R["features"] = {"names": FEATURE_COLS, "records_without_rate": no_rate,
                     "median_hr_bpm": round(float(feats.hr_mean.median()), 2),
                     "fallback_lead_used": int((feats.detect_lead != sp.DETECT_LEADS[0]).sum())}

    # ---------------------------------------------------------------- 4 detector validation
    log_section("4  Detector validation against the rhythm statements")
    rhythm = pdata.rhythm_codes(meta, root)
    groups = {}
    for code in ("SBRAD", "SR", "SARRH", "STACH", "AFIB", "AFLT"):
        mask = rhythm.apply(lambda c, code=code: code in c).values
        vals = feats.hr_mean.values[mask]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            groups[code] = vals
            print(f"  {code:6s} n={len(vals):5d}  median {np.median(vals):6.1f} bpm  "
                  f"IQR {np.percentile(vals, 25):.1f}-{np.percentile(vals, 75):.1f}")
    R["detector_validation"] = {k: {"n": int(len(v)), "median_hr": round(float(np.median(v)), 1),
                                    "iqr": [round(float(np.percentile(v, 25)), 1),
                                            round(float(np.percentile(v, 75)), 1)]}
                                for k, v in groups.items()}
    # The headline check: bradycardia below 60, tachycardia above 100, on records the detector
    # knew nothing about.
    if "SBRAD" in groups and "STACH" in groups:
        checks = {"SBRAD_median_under_60": bool(np.median(groups["SBRAD"]) < 60),
                  "STACH_median_over_100": bool(np.median(groups["STACH"]) > 100)}
        if "AFIB" in groups and "SR" in groups:
            afib_rmssd = feats.rmssd_ms.values[rhythm.apply(lambda c: "AFIB" in c).values]
            sr_rmssd = feats.rmssd_ms.values[rhythm.apply(lambda c: "SR" in c).values]
            afib_rmssd, sr_rmssd = afib_rmssd[~np.isnan(afib_rmssd)], sr_rmssd[~np.isnan(sr_rmssd)]
            checks["AFIB_rmssd_above_SR"] = bool(np.median(afib_rmssd) > np.median(sr_rmssd))
            R["detector_validation"]["rmssd_ms_median"] = {
                "AFIB": round(float(np.median(afib_rmssd)), 1),
                "SR": round(float(np.median(sr_rmssd)), 1)}
            print(f"  RMSSD median: AFIB {np.median(afib_rmssd):.1f} ms vs "
                  f"sinus rhythm {np.median(sr_rmssd):.1f} ms")
        R["detector_validation"]["checks"] = checks
        print(f"  checks: {checks}")

    # ---------------------------------------------------------------- 5 models
    log_section("5  Models")
    y = meta.label.values
    Fm = feats[FEATURE_COLS].values.astype(np.float64)
    tr, va, te = idx["train"], idx["val"], idx["test"]
    R["models"] = {}
    curves = {}

    print("  logistic regression on heart-rate features")
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=2000, class_weight="balanced",
                                          random_state=SEED))
    with quiet_accelerate():
        lr.fit(Fm[tr], y[tr])
        p_va = finite("logistic regression", lr.predict_proba(Fm[va])[:, 1])
        p_te = finite("logistic regression", lr.predict_proba(Fm[te])[:, 1])
    thr = youden_threshold(y[va], p_va)
    R["models"]["logistic_regression_features"] = metrics_at(y[te], p_te, thr)
    curves["Logistic regression (HR features)"] = (p_te, R["models"]
                                                   ["logistic_regression_features"]["roc_auc"],
                                                   R["models"]["logistic_regression_features"]
                                                   ["pr_auc"])
    print(f"    test ROC-AUC {R['models']['logistic_regression_features']['roc_auc']}")

    print("  random forest on heart-rate features")
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=-1,
                                              class_weight="balanced_subsample",
                                              random_state=SEED))
    with quiet_accelerate():
        rf.fit(Fm[tr], y[tr])
        p_va = finite("random forest", rf.predict_proba(Fm[va])[:, 1])
        p_te = finite("random forest", rf.predict_proba(Fm[te])[:, 1])
    thr = youden_threshold(y[va], p_va)
    R["models"]["random_forest_features"] = metrics_at(y[te], p_te, thr)
    curves["Random forest (HR features)"] = (p_te, R["models"]["random_forest_features"]["roc_auc"],
                                             R["models"]["random_forest_features"]["pr_auc"])
    imp = sorted(zip(FEATURE_COLS, rf[-1].feature_importances_), key=lambda kv: -kv[1])
    R["models"]["random_forest_features"]["importance"] = {k: round(float(v), 4) for k, v in imp}
    print(f"    test ROC-AUC {R['models']['random_forest_features']['roc_auc']}")
    print(f"    top features: {', '.join(f'{k} {v:.3f}' for k, v in imp[:4])}")

    print("  1D CNN on the filtered 12-lead waveforms")
    # Pull the three splits out of the memory-mapped cache once; indexing a memmap copies only
    # the rows asked for, so peak memory stays near the size of the data itself.
    Xtr, Xva, Xte = np.asarray(X[tr]), np.asarray(X[va]), np.asarray(X[te])
    cnn, history, device = models.train_cnn(Xtr, y[tr], Xva, y[va],
                                            epochs=args.epochs, batch=args.batch, seed=SEED)
    p_va = models.predict(cnn, Xva, device)
    p_te = models.predict(cnn, Xte, device)
    thr = youden_threshold(y[va], p_va)
    R["models"]["cnn_waveform"] = metrics_at(y[te], p_te, thr)
    R["models"]["cnn_waveform"]["history"] = history
    R["models"]["cnn_waveform"]["parameters"] = int(sum(p.numel() for p in cnn.parameters()))
    curves["1D CNN (raw 12-lead)"] = (p_te, R["models"]["cnn_waveform"]["roc_auc"],
                                      R["models"]["cnn_waveform"]["pr_auc"])
    torch.save(cnn.state_dict(), RES / "ecgnet.pt")
    print(f"    test ROC-AUC {R['models']['cnn_waveform']['roc_auc']}  "
          f"({R['models']['cnn_waveform']['parameters']:,} parameters)")

    # ---------------------------------------------------------------- 6 report
    log_section("6  Figures and report")
    drift = meta[(meta.baseline_drift.notna()) & (meta.baseline_drift != "")]
    pick = int(np.where(meta.index == drift.index[0])[0][0]) if len(drift) else 0
    figures.fig_preprocessing(np.asarray(raw[pick]), sp.filter_ecg(np.asarray(raw[pick])),
                              sp.FS, FIG / "fig1_preprocessing.png", int(meta.index[pick]))
    pk, lead_idx = sp.detect_best_lead(np.asarray(X[pick]))
    figures.fig_r_peaks(np.asarray(X[pick])[lead_idx], pk, sp.FS,
                        FIG / "fig2_rpeak_detection.png", int(meta.index[pick]),
                        pdata.LEADS[lead_idx])
    if groups:
        figures.fig_hr_validation(groups, FIG / "fig3_hr_validation.png")
    figures.fig_roc_pr(curves, y[te], FIG / "fig4_roc_curves.png")
    figures.fig_training(history, y[te], p_te, R["models"]["cnn_waveform"]["threshold"],
                         FIG / "fig5_training_confusion.png")
    print(f"  five figures written to {FIG}")

    table = pd.DataFrame([{"model": k, **{m: v[m] for m in
                                          ("roc_auc", "pr_auc", "f1", "sensitivity",
                                           "specificity", "precision", "accuracy", "brier")}}
                          for k, v in R["models"].items()])
    table.to_csv(RES / "metrics_table.csv", index=False)
    # Per-record test probabilities, so figures can be redrawn (scripts/refresh_figures.py) and
    # the predictions audited without retraining anything.
    pd.DataFrame({"ecg_id": meta.index.values[te], "label": y[te],
                  **{name: probs for name, (probs, _, _) in curves.items()}}).to_csv(
        RES / "test_predictions.csv", index=False)
    R["wall_seconds"] = round(time.time() - t_start, 1)
    (RES / "results.json").write_text(json.dumps(R, indent=2, default=str))
    print(f"\n{table.to_string(index=False)}")
    print(f"\n  results/results.json and results/metrics_table.csv written "
          f"({R['wall_seconds']} s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
