"""Fill README.template.md from results/results.json, so no number is transcribed by hand.

    python scripts/render_readme.py        # writes README.md

Every {{placeholder}} in the template must resolve, or the script fails loudly rather than
publishing a README with a hole in it.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
RHYTHM_LABEL = {
    "SBRAD": "sinus bradycardia (SBRAD)",
    "SR": "sinus rhythm (SR)",
    "SARRH": "sinus arrhythmia (SARRH)",
    "STACH": "sinus tachycardia (STACH)",
    "AFIB": "atrial fibrillation (AFIB)",
    "AFLT": "atrial flutter (AFLT)",
}


def main() -> int:
    R = json.loads((ROOT / "results" / "results.json").read_text())
    m = R["models"]
    lr, rf, cnn = (m["logistic_regression_features"], m["random_forest_features"],
                   m["cnn_waveform"])
    cb, splits, dv = R["class_balance"], R["splits"], R["detector_validation"]
    hist = cnn["history"]
    best = max(hist, key=lambda h: h["val_auc"])

    v = {
        "records_used": f"{R['records_used']:,}",
        "n_patients": f"{R['n_patients']:,}",
        "n_features": len(R["features"]["names"]),
        "seed": R["seed"],
        "widths": "64/128/192/256",
        "cnn_params": f"{cnn['parameters']:,}",
        "test_n": f"{splits['test']['n']:,}",
        "test_pos": f"{round(splits['test']['n'] * splits['test']['abnormal_fraction']):,}",
        "abnormal_pct": f"{cb['abnormal_fraction']:.0%}",
        "median_hr": R["features"]["median_hr_bpm"],
        "hr_fail": f"{R['features']['records_without_rate']:,}",
        "hr_measured": f"{R['records_used'] - R['features']['records_without_rate']:,}",
        "causal_shift": "10 ms late",
        "wall_min": f"{R['wall_seconds'] / 60:.0f}",
        "cnn_min": f"{sum(h['seconds'] for h in hist) / 60:.0f} minutes",
    }
    for key, d in (("lr", lr), ("rf", rf), ("cnn", cnn)):
        v[f"{key}_auc"] = f"{d['roc_auc']:.3f}"
        v[f"{key}_ap"] = f"{d['pr_auc']:.3f}"
        v[f"{key}_f1"] = f"{d['f1']:.3f}"
        v[f"{key}_sens"] = f"{d['sensitivity']:.3f}"
        v[f"{key}_spec"] = f"{d['specificity']:.3f}"

    v["class_balance_sentence"] = (
        f"That leaves {cb['normal']:,} normal and {cb['abnormal']:,} abnormal recordings "
        f"({cb['abnormal_fraction']:.1%} abnormal), so the task is close to balanced and ROC-AUC is "
        f"a fair primary metric; PR-AUC is reported alongside it anyway.")
    v["dropped_sentence"] = (
        f"{R['dropped_no_diagnostic_statement']:,} of the {R['records_in_database']:,} published "
        f"records carry no diagnostic statement at all and are dropped.")
    fb = R["features"]["fallback_lead_used"]
    v["fallback_sentence"] = (
        f"Lead II sufficed for {R['records_used'] - fb:,} records; {fb:,} needed a fallback lead."
        if fb else "Lead II sufficed for every record in this release.")

    rows, order = [], [k for k in RHYTHM_LABEL if k in dv]
    for k in order:
        d = dv[k]
        rows.append(f"| {RHYTHM_LABEL[k]} | {d['n']:,} | {d['median_hr']:.0f} bpm "
                    f"(IQR {d['iqr'][0]:.0f}–{d['iqr'][1]:.0f}) |")
    v["validation_rows"] = "\n".join(rows)

    # Two clauses, built so they can never contradict each other: what was measured, then the
    # verdict on the clinical cut-offs, which is only claimed when the checks actually ran and passed.
    checks = dv.get("checks", {})
    bits = []
    if "SBRAD" in dv:
        bits.append(f"records a cardiologist called bradycardic measure a median "
                    f"{dv['SBRAD']['median_hr']:.0f} bpm")
    if "STACH" in dv:
        bits.append(f"tachycardic ones measure {dv['STACH']['median_hr']:.0f} bpm")
    measured = (f"The detector was given no labels, yet {' and '.join(bits)}."
                if bits else "The detector was given no labels.")

    ran = [k for k in ("SBRAD_median_under_60", "STACH_median_over_100") if k in checks]
    if ran and all(checks[k] for k in ran):
        verdict = (" The 60 and 100 bpm clinical cut-offs fall where the annotations say they "
                   "should, which is independent evidence that the rate measurement is sound "
                   "rather than merely self-consistent.")
    elif ran:
        failed = [k for k in ran if not checks[k]]
        verdict = (f" One threshold check did not pass ({', '.join(failed)}); see `results.json`.")
    else:
        verdict = " No threshold check was available for this run; see `results.json`."
    v["validation_sentence"] = measured + verdict

    rm = dv.get("rmssd_ms_median", {})
    if rm:
        ratio = rm["AFIB"] / rm["SR"] if rm.get("SR") else float("nan")
        v["rmssd_sentence"] = (f"median RMSSD is {rm['AFIB']:.0f} ms in atrial fibrillation against "
                               f"{rm['SR']:.0f} ms in sinus rhythm, a {ratio:.1f}× difference.")
    else:
        v["rmssd_sentence"] = "the comparison is in `results.json`."

    v["best_epoch_sentence"] = (
        f"the best of {len(hist)} epochs was epoch {best['epoch']} at validation ROC-AUC "
        f"{best['val_auc']:.4f}.")

    text = (ROOT / "README.template.md").read_text()
    missing = {k for k in re.findall(r"\{\{(\w+)\}\}", text)} - set(v)
    if missing:
        print(f"ERROR: template placeholders with no value: {sorted(missing)}", file=sys.stderr)
        return 1
    for k, val in v.items():
        text = text.replace("{{" + k + "}}", str(val))
    (ROOT / "README.md").write_text(text)
    print(f"README.md written ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
