"""Loading PTB-XL: records, diagnostic labels and the official patient-stratified folds.

PTB-XL ships 21,799 ten-second 12-lead recordings from 18,869 patients, each annotated with
SCP-ECG statements. `scp_statements.csv` maps every statement to one of five diagnostic
superclasses (NORM, MI, STTC, CD, HYP). We collapse those to a binary target:

    0 = normal ECG      (the record's only diagnostic superclass is NORM)
    1 = abnormal ECG    (any other diagnostic superclass is present)

Records carrying no *diagnostic* statement at all (only form or rhythm statements, or nothing
that is marked diagnostic) are dropped: they cannot be called normal or abnormal, and silently
filing them under either label would poison both classes. The count is logged.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

SAMPLING_RATE = 100          # Hz; PTB-XL's records100/ downsampled set
SIGNAL_LENGTH = 1000         # samples = 10 s
# Clinical display convention, used for figure labels. PTB-XL's own WFDB headers spell the
# augmented limb leads AVR/AVL/AVF, so header checks compare case-insensitively.
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
HEADER_LEADS = [lead.upper() for lead in LEADS]

# The official PTB-XL recommendation: folds are patient-stratified, so no patient appears in
# two folds, and folds 9 and 10 were reviewed by a human cardiologist.
TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7, 8)
VAL_FOLDS = (9,)
TEST_FOLDS = (10,)


def find_root(raw_dir: Path) -> Path:
    """Locate the extracted PTB-XL directory (the one holding ptbxl_database.csv)."""
    hits = sorted(raw_dir.glob("**/ptbxl_database.csv"))
    if not hits:
        raise FileNotFoundError(f"ptbxl_database.csv not found under {raw_dir}")
    return hits[0].parent


def load_metadata(root: Path, log: dict | None = None) -> pd.DataFrame:
    """Read the record table, attach the binary label, and drop undiagnosable records."""
    df = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df.scp_codes.apply(ast.literal_eval)

    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diagnostic = scp[scp.diagnostic == 1].diagnostic_class.to_dict()

    def superclasses(codes: dict) -> set:
        return {diagnostic[c] for c in codes if c in diagnostic}

    df["superclass"] = df.scp_codes.apply(superclasses)
    n_all = len(df)
    undiagnosable = df.superclass.apply(len) == 0
    df = df[~undiagnosable].copy()

    # 0 = normal, 1 = abnormal. A record showing NORM *and* something else is abnormal: the
    # extra finding is the clinically relevant part.
    df["label"] = (df.superclass != {"NORM"}).astype(int)
    df["label_name"] = np.where(df.label == 1, "abnormal", "normal")

    if log is not None:
        log["records_in_database"] = int(n_all)
        log["dropped_no_diagnostic_statement"] = int(undiagnosable.sum())
        log["records_used"] = int(len(df))
        log["n_patients"] = int(df.patient_id.nunique())
        log["class_balance"] = {
            "normal": int((df.label == 0).sum()),
            "abnormal": int((df.label == 1).sum()),
            "abnormal_fraction": round(float(df.label.mean()), 4),
        }
        log["superclass_counts"] = {
            k: int(df.superclass.apply(lambda s: k in s).sum())
            for k in ["NORM", "MI", "STTC", "CD", "HYP"]
        }
    return df


def split_indices(df: pd.DataFrame) -> dict:
    """Train / validation / test positions, using PTB-XL's own stratified folds."""
    pos = {name: np.where(df.strat_fold.isin(folds))[0]
           for name, folds in (("train", TRAIN_FOLDS), ("val", VAL_FOLDS), ("test", TEST_FOLDS))}
    # Patient-level disjointness is a property of the published folds; assert it rather than trust it.
    pids = {k: set(df.patient_id.values[v]) for k, v in pos.items()}
    assert not (pids["train"] & pids["test"]), "patient leakage between train and test"
    assert not (pids["train"] & pids["val"]), "patient leakage between train and validation"
    assert not (pids["val"] & pids["test"]), "patient leakage between validation and test"
    return pos


def load_signals(root: Path, df: pd.DataFrame, cache: Path) -> np.ndarray:
    """Read every record's 100 Hz waveform into one (N, 12, 1000) array, cached on disk.

    wfdb returns (samples, leads) in millivolts; we transpose to (leads, samples) because the
    1D CNN wants leads as channels.
    """
    if cache.exists():
        arr = np.load(cache, mmap_mode="r")
        if arr.shape == (len(df), len(LEADS), SIGNAL_LENGTH):
            return arr
        print(f"  cache {cache.name} has shape {arr.shape}, expected "
              f"{(len(df), len(LEADS), SIGNAL_LENGTH)} — rebuilding")

    out = np.zeros((len(df), len(LEADS), SIGNAL_LENGTH), dtype=np.float32)
    for i, fname in enumerate(df.filename_lr.values):
        sig, fields = wfdb.rdsamp(str(root / fname))
        assert fields["fs"] == SAMPLING_RATE, f"{fname}: fs {fields['fs']}, expected {SAMPLING_RATE}"
        assert [s.upper() for s in fields["sig_name"]] == HEADER_LEADS, \
            f"{fname}: lead order {fields['sig_name']}"
        out[i] = sig.T[:, :SIGNAL_LENGTH]
        if (i + 1) % 2500 == 0:
            print(f"  read {i + 1}/{len(df)} records")
    # A handful of PTB-XL records contain NaN samples where a lead dropped out.
    n_nan = int(np.isnan(out).any(axis=(1, 2)).sum())
    if n_nan:
        print(f"  {n_nan} record(s) contain NaN samples; filling with 0 mV")
        out = np.nan_to_num(out, nan=0.0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def rhythm_codes(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Per-record rhythm statements (SR, SBRAD, STACH, AFIB, ...), used to validate the R-peak
    detector against the cardiologists' own reading of the rate."""
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    rhythm = set(scp[scp.rhythm == 1].index)
    out = df.scp_codes.apply(lambda c: sorted(set(c) & rhythm))
    return out.rename("rhythm")


if __name__ == "__main__":  # quick look at the labels without running the whole pipeline
    import sys
    root = find_root(Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw"))
    log = {}
    load_metadata(root, log)
    print(json.dumps(log, indent=2))
