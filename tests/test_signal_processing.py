"""Checks on the filters and the QRS detector, using signals whose answer we already know.

Run with:  .venv/bin/python tests/test_signal_processing.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import signal_processing as sp


def synthetic_ecg(bpm=72.0, seconds=10.0, fs=sp.FS, wander_mv=0.6, noise_mv=0.02, jitter=0.0,
                  seed=0):
    """A crude but adequate 12-lead stand-in: Gaussian QRS spikes on a wandering baseline."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    rr = 60.0 / bpm
    times = np.arange(rr, seconds, rr)
    if jitter:
        times = times + rng.normal(0, jitter, len(times))
    ecg = np.zeros(n)
    for tp in times:
        ecg += 1.4 * np.exp(-0.5 * ((t - tp) / 0.012) ** 2)       # R wave
        ecg -= 0.25 * np.exp(-0.5 * ((t - tp + 0.035) / 0.012) ** 2)  # Q
        ecg -= 0.30 * np.exp(-0.5 * ((t - tp - 0.035) / 0.014) ** 2)  # S
        ecg += 0.22 * np.exp(-0.5 * ((t - tp - 0.22) / 0.045) ** 2)   # T
    wander = wander_mv * np.sin(2 * np.pi * 0.25 * t) + 0.3 * wander_mv * np.sin(2 * np.pi * 0.1 * t)
    sig = ecg + wander + rng.normal(0, noise_mv, n)
    return np.tile(sig, (12, 1)).astype(np.float32), times


def check(name, condition, detail=""):
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{'  — ' + detail if detail else ''}")
    return bool(condition)


def main():
    ok = True
    print("filtering")
    raw, _ = synthetic_ecg(wander_mv=1.0)
    before = sp.baseline_power_ratio(raw[1])
    filt = sp.filter_ecg(raw)
    after = sp.baseline_power_ratio(filt[1])
    ok &= check("baseline power below 0.5 Hz is cut by >20x", after < before / 20,
                f"{before:.4f} -> {after:.6f}")
    # Amplitude preservation has to be measured on a wander-free signal: the peak-to-peak of the
    # wandering version is dominated by the 2 mV excursion of the baseline itself, not by the QRS.
    clean, truth = synthetic_ecg(wander_mv=0.0, noise_mv=0.0)
    clean_f = sp.filter_ecg(clean)
    ok &= check("filtering preserves QRS amplitude within 10%",
                abs(np.ptp(clean_f[1]) / np.ptp(clean[1]) - 1) < 0.10,
                f"ptp {np.ptp(clean[1]):.2f} -> {np.ptp(clean_f[1]):.2f} mV")

    # Peak position must be compared within ONE beat: with a noiseless periodic signal every beat
    # has the same height, so a whole-signal argmax picks an arbitrary one of them.
    def peak_near(sig, t_centre, half=0.10):
        lo, hi = int((t_centre - half) * sp.FS), int((t_centre + half) * sp.FS)
        return lo + int(np.argmax(sig[lo:hi]))

    centre = float(truth[3])
    ok &= check("zero-phase: R peak stays at the same sample",
                peak_near(clean_f[1], centre) == peak_near(clean[1], centre),
                f"sample {peak_near(clean[1], centre)} -> {peak_near(clean_f[1], centre)}")
    # And show why filtfilt was worth it: the same filter run causally drags the peak later.
    from scipy import signal as _sg
    causal = _sg.sosfilt(sp._SOS_LP, _sg.sosfilt(sp._SOS_HP, clean[1]))
    shift = peak_near(causal, centre) - peak_near(clean[1], centre)
    ok &= check("a causal version of the same filter does shift it", shift > 0,
                f"{shift} samples = {shift * 1000 / sp.FS:.0f} ms late")

    print("scaling")
    scaled = sp.robust_scale(filt)
    ok &= check("inter-lead amplitude ratios survive scaling",
                np.allclose(scaled[0] / np.ptp(scaled[0]), scaled[5] / np.ptp(scaled[5]), atol=1e-5))

    print("QRS detection")
    for bpm in (45, 60, 72, 100, 140):
        raw, truth = synthetic_ecg(bpm=bpm, seed=int(bpm))
        rec = sp.robust_scale(sp.filter_ecg(raw))
        peaks, lead = sp.detect_best_lead(rec)
        feats = sp.hrv_features(peaks, rec, lead, raw[lead])
        err = abs(feats["hr_mean"] - bpm)
        ok &= check(f"{bpm} bpm recovered within 2 bpm", err < 2.0,
                    f"detected {feats['hr_mean']:.1f} bpm from {len(peaks)} beats "
                    f"(truth {len(truth)})")

    print("missed-beat search-back")
    raw, truth = synthetic_ecg(bpm=70, seed=3)
    raw[:, 420:470] *= 0.25          # attenuate one beat, as a dropped electrode would
    rec = sp.robust_scale(sp.filter_ecg(raw))
    peaks, lead = sp.detect_best_lead(rec)
    ok &= check("attenuated beat still found", len(peaks) >= len(truth) - 1,
                f"{len(peaks)} of {len(truth)}")

    print("variability")
    steady, _ = synthetic_ecg(bpm=70, jitter=0.0, seed=4)
    erratic, _ = synthetic_ecg(bpm=70, jitter=0.12, seed=4)
    vals = []
    for sig in (steady, erratic):
        rec = sp.robust_scale(sp.filter_ecg(sig))
        pk, lead = sp.detect_best_lead(rec)
        vals.append(sp.hrv_features(pk, rec, lead, sig[lead])["rmssd_ms"])
    ok &= check("RMSSD separates a regular from an irregular rhythm", vals[1] > 3 * vals[0],
                f"{vals[0]:.1f} ms vs {vals[1]:.1f} ms")

    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
