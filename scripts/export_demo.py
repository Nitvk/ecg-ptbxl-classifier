"""Export a handful of real test-fold records for the interactive demo page.

Picks recordings that show different things — clean normal, heavy baseline drift, each
diagnostic superclass, an irregular rhythm, a slow one and a fast one — and writes raw and
filtered waveforms, detected R peaks, the measured features, the CNN's probability and the
cardiologist's actual statements to one JSON file.

Waveforms are quantised to 5 microvolt integer steps to keep the file small; that is well below
the amplitude resolution of the 100 Hz recordings and invisible on screen.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
import models  # noqa: E402
import ptbxl_data as pdata  # noqa: E402
import signal_processing as sp  # noqa: E402

QUANT = 0.005          # mV per integer step


def main() -> int:
    root = pdata.find_root(ROOT / "data" / "raw")
    meta = pdata.load_metadata(root, {})
    idx = pdata.split_indices(meta)
    feats = pd.read_csv(ROOT / "data" / "processed" / "features.csv", index_col=0)
    raw_all = np.load(ROOT / "data" / "processed" / "signals_raw.npy", mmap_mode="r")
    filt_all = np.load(ROOT / "data" / "processed" / "signals_filtered.npy", mmap_mode="r")
    preds = pd.read_csv(ROOT / "results" / "test_predictions.csv").set_index("ecg_id")
    cnn_col = "1D CNN (raw 12-lead)"

    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    descr = scp["description"].to_dict() if "description" in scp else {}
    rhythm_set = set(scp[scp.rhythm == 1].index)

    te = idx["test"]
    test_meta = meta.iloc[te]
    R_thr = json.loads((ROOT / "results" / "results.json").read_text())["models"]["cnn_waveform"]["threshold"]

    def pick(fn):
        """The *median-confidence* test record matching a predicate.

        Taking the first match, or the one the model is surest about, would make the demo a
        highlight reel. Taking the record whose CNN probability is the median for its category
        gives a typical case: half the category is handled better, half worse. Deterministic,
        and stated on the page itself.
        """
        hits = [(pos, ecg_id) for pos, ecg_id in zip(te, test_meta.index)
                if fn(meta.loc[ecg_id], feats.loc[ecg_id])]
        if not hits:
            return None
        probs = np.array([preds.loc[e, cnn_col] for _, e in hits])
        return hits[int(np.argsort(probs)[len(probs) // 2])], len(hits)

    # baseline_drift is NaN for most records, and float('nan') is truthy, so `x or ""` does NOT
    # give an empty string here — test the type instead.
    def flagged_drift(m):
        return isinstance(m.baseline_drift, str) and m.baseline_drift.strip() != ""

    thr = R_thr
    wanted = [
        ("Clean normal ECG", lambda m, f: m.superclass == {"NORM"} and not flagged_drift(m)
         and 55 <= f.hr_mean <= 90 and f.baseline_power < 0.3),
        ("Normal, heavy baseline drift", lambda m, f: m.superclass == {"NORM"}
         and flagged_drift(m) and f.baseline_power > 0.5),
        ("Myocardial infarction", lambda m, f: "MI" in m.superclass),
        ("ST/T change", lambda m, f: "STTC" in m.superclass),
        ("Conduction disturbance", lambda m, f: "CD" in m.superclass),
        ("Hypertrophy", lambda m, f: "HYP" in m.superclass),
        ("Atrial fibrillation", lambda m, f: "AFIB" in m.scp_codes),
        ("Sinus bradycardia", lambda m, f: "SBRAD" in m.scp_codes),
        ("Sinus tachycardia", lambda m, f: "STACH" in m.scp_codes),
        # Two failure modes, shown deliberately: a typical miss and a typical false alarm.
        # Median-of-category again, so these are ordinary errors rather than the worst ones.
        ("Where it fails: missed abnormal",
         lambda m, f: m.label == 1 and preds.loc[m.name, cnn_col] < thr),
        ("Where it fails: false alarm",
         lambda m, f: m.label == 0 and preds.loc[m.name, cnn_col] >= thr),
    ]

    records = []
    for title, pred in wanted:
        got = pick(pred)
        if not got:
            print(f"  no test record matched: {title}")
            continue
        (pos, ecg_id), n_cat = got
        row, f = meta.loc[ecg_id], feats.loc[ecg_id]
        raw = np.asarray(raw_all[pos])
        # For display, filter straight from raw so the trace stays in millivolts. The cached
        # signals_filtered.npy is additionally IQR-scaled (that is what the CNN consumes), so its
        # amplitudes are unitless. R peaks are detected on the cached array, so the markers match
        # the heart-rate features in features.csv exactly.
        filt = sp.filter_ecg(raw)
        peaks, lead_idx = sp.detect_best_lead(np.asarray(filt_all[pos]))
        codes = row.scp_codes
        records.append({
            "id": int(ecg_id), "title": title, "category_n": int(n_cat),
            "age": None if pd.isna(row.age) else int(row.age),
            "sex": "female" if row.sex == 1 else "male",
            "label": int(row.label), "label_name": row.label_name,
            "superclass": sorted(row.superclass),
            "statements": [{"code": c, "text": descr.get(c, c),
                            "rhythm": c in rhythm_set} for c in codes],
            "report": str(row.report)[:200] if pd.notna(row.report) else "",
            "drift_flag": str(row.baseline_drift or ""),
            "cnn_probability": round(float(preds.loc[ecg_id, cnn_col]), 4),
            "detect_lead": pdata.LEADS[lead_idx],
            "peaks": [round(float(p), 2) for p in peaks],
            "hr": None if np.isnan(f.hr_mean) else round(float(f.hr_mean), 1),
            "rmssd": None if np.isnan(f.rmssd_ms) else round(float(f.rmssd_ms), 1),
            "sdnn": None if np.isnan(f.sdnn_ms) else round(float(f.sdnn_ms), 1),
            "baseline_power": round(float(f.baseline_power), 3),
            "raw": [[int(v) for v in np.round(lead / QUANT)] for lead in raw],
            "filtered": [[int(v) for v in np.round(lead / QUANT)] for lead in filt],
        })
        thr = R_thr
        correct = (records[-1]["cnn_probability"] >= thr) == bool(row.label)
        print(f"  {title:30s} record {ecg_id:5d}  median of {n_cat:4d}  "
              f"p={records[-1]['cnn_probability']:.3f}  truth={row.label_name:8s} "
              f"{'correct' if correct else 'WRONG'}")

    R = json.loads((ROOT / "results" / "results.json").read_text())
    out = {
        "quant_mv": QUANT, "fs": sp.FS, "leads": pdata.LEADS,
        "threshold": R["models"]["cnn_waveform"]["threshold"],
        "metrics": {k: {m: v[m] for m in ("roc_auc", "pr_auc", "f1", "sensitivity", "specificity")}
                    for k, v in R["models"].items()},
        "dataset": {"records": R["records_used"], "patients": R["n_patients"],
                    "test_n": R["splits"]["test"]["n"],
                    "abnormal_fraction": R["class_balance"]["abnormal_fraction"]},
        "validation": R["detector_validation"],
        "records": records,
    }
    dest = ROOT / "demo" / "demo_data.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(f"\n  {len(records)} records -> {dest} ({dest.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
