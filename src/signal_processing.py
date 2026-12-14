"""Filtering raw ECG, finding R peaks, and turning beat timing into heart-rate features.

Three stages, in order:

1. `filter_ecg`  - removes baseline wander and high-frequency muscle noise.
2. `detect_r_peaks` - a Pan-Tompkins style QRS detector with search-back, run on one lead.
3. `hrv_features` - rate and variability features computed from the R-peak series.

Design notes that matter for a 12-lead diagnostic recording:

* **Baseline wander** (respiration, electrode motion, 0.05-0.5 Hz) is removed with a zero-phase
  Butterworth high-pass at 0.5 Hz. Zero-phase (`filtfilt`) matters: a causal filter shifts the
  ST segment in time, and ST shape is exactly what separates the MI and STTC classes from normal.
  0.5 Hz is the monitoring-mode corner, above the 0.05 Hz diagnostic standard, so it does flatten
  some genuine ST deviation. That trade is stated in the README's limitations.
* **Powerline interference** needs no notch filter here. These records are the 100 Hz version, so
  Nyquist is 50 Hz and the anti-alias filter applied during downsampling has already removed
  European 50 Hz mains. A 50 Hz notch at fs = 100 Hz would sit exactly at Nyquist and do nothing
  useful. We low-pass at 40 Hz instead, which is the AHA diagnostic bandwidth for adults and
  removes EMG noise.
* **Scaling** divides every lead of a record by one shared robust scale, not by its own standard
  deviation. Per-lead scaling would destroy the relative amplitudes between leads, and those
  amplitudes are the whole basis of hypertrophy (HYP) and axis findings.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sg

FS = 100                      # Hz
HP_HZ = 0.5                   # baseline-wander corner
LP_HZ = 40.0                  # EMG / diagnostic bandwidth ceiling
QRS_BAND = (5.0, 15.0)        # Pan-Tompkins passband, where QRS energy peaks
INTEGRATION_MS = 150          # Pan-Tompkins moving-window width, ~ one QRS complex
REFRACTORY_MS = 250           # physiological floor on the RR interval (240 bpm)
SEARCHBACK_FACTOR = 1.66      # an RR this much longer than the median means a missed beat
DETECT_LEADS = (1, 0, 10)     # lead II first, then I, then V5 (index into ptbxl_data.LEADS)


# --------------------------------------------------------------------------- filtering

def _butter(order, cutoff, btype):
    return sg.butter(order, cutoff, btype=btype, fs=FS, output="sos")


_SOS_HP = _butter(3, HP_HZ, "highpass")
_SOS_LP = _butter(4, LP_HZ, "lowpass")
_SOS_QRS = sg.butter(2, QRS_BAND, btype="bandpass", fs=FS, output="sos")


def filter_ecg(x: np.ndarray) -> np.ndarray:
    """Zero-phase high-pass then low-pass. Accepts (leads, samples) or (n, leads, samples)."""
    y = sg.sosfiltfilt(_SOS_HP, x, axis=-1)
    y = sg.sosfiltfilt(_SOS_LP, y, axis=-1)
    return np.ascontiguousarray(y, dtype=np.float32)


def robust_scale(x: np.ndarray) -> np.ndarray:
    """Centre each lead on its own median, then divide the whole record by one shared IQR.

    The shared divisor keeps inter-lead amplitude ratios intact. The IQR is used instead of the
    standard deviation because a single motion artefact can inflate the SD of a 10 s strip.
    """
    med = np.median(x, axis=-1, keepdims=True)
    y = x - med
    q75, q25 = np.percentile(y, [75, 25], axis=(-2, -1), keepdims=True)
    iqr = np.maximum(q75 - q25, 1e-6)          # flat-line records would divide by zero
    return np.ascontiguousarray(y / iqr, dtype=np.float32)


def baseline_power_ratio(x: np.ndarray) -> float:
    """Share of a lead's power below 0.5 Hz: how much baseline wander it carried before filtering."""
    f, pxx = sg.welch(x, fs=FS, nperseg=min(512, len(x)))
    total = float(pxx.sum())
    return float(pxx[f < HP_HZ].sum() / total) if total > 0 else 0.0


# ------------------------------------------------------------------- QRS detection

def _integrate(lead: np.ndarray) -> np.ndarray:
    """Pan-Tompkins front end: band-pass, differentiate, square, moving-window integrate."""
    band = sg.sosfiltfilt(_SOS_QRS, lead)
    deriv = np.gradient(band)                                   # QRS slope
    squared = deriv ** 2                                        # positive, emphasises steep slopes
    width = max(3, int(INTEGRATION_MS / 1000 * FS))
    return np.convolve(squared, np.ones(width) / width, mode="same")


def _parabolic(y: np.ndarray, i: int) -> float:
    """Sub-sample peak position by fitting a parabola to the three samples around index i.

    At 100 Hz one sample is 10 ms, which is coarse next to beat-to-beat variability of a few ms.
    Interpolating recovers most of that resolution and materially improves RMSSD and pNN50.
    """
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
    denom = a - 2 * b + c
    return float(i) if denom == 0 else float(i) + 0.5 * (a - c) / denom


def detect_r_peaks(lead: np.ndarray) -> np.ndarray:
    """R-peak sample positions (float, sub-sample refined) for one filtered lead."""
    integrated = _integrate(lead)
    if not np.any(integrated > 0):
        return np.array([], dtype=float)

    # Robust amplitude reference: the 98th percentile ignores a lone artefact spike that would
    # otherwise set the threshold so high that every real beat is missed.
    thr = 0.35 * np.percentile(integrated, 98)
    distance = max(1, int(REFRACTORY_MS / 1000 * FS))
    peaks, _ = sg.find_peaks(integrated, height=thr, distance=distance)

    # Search-back: where an interval is far longer than the running median, re-scan that gap at
    # half threshold. This is what stops a single low-amplitude beat from halving the reported rate.
    if len(peaks) >= 3:
        rr = np.diff(peaks)
        med = float(np.median(rr))
        extra = []
        for a, b in zip(peaks[:-1], peaks[1:]):
            if b - a > SEARCHBACK_FACTOR * med:
                seg = integrated[a + distance:b - distance]
                if len(seg) > 2:
                    sub, _ = sg.find_peaks(seg, height=thr * 0.5, distance=distance)
                    extra.extend((sub + a + distance).tolist())
        if extra:
            peaks = np.unique(np.concatenate([peaks, np.asarray(extra, dtype=int)]))

    # The integration window smears the peak; move each detection onto the true R wave by taking
    # the largest absolute deflection within +/- 60 ms, then refine to sub-sample precision.
    win = max(1, int(0.06 * FS))
    refined = []
    for p in peaks:
        lo, hi = max(0, p - win), min(len(lead), p + win + 1)
        local = int(np.argmax(np.abs(lead[lo:hi]))) + lo
        refined.append(_parabolic(np.abs(lead), local))
    return np.unique(np.asarray(refined, dtype=float))


def detect_best_lead(record: np.ndarray) -> tuple[np.ndarray, int]:
    """Try lead II, then I, then V5, and keep the first that yields a usable beat train."""
    for lead_idx in DETECT_LEADS:
        peaks = detect_r_peaks(record[lead_idx])
        if len(peaks) >= 4:
            return peaks, lead_idx
    return detect_r_peaks(record[DETECT_LEADS[0]]), DETECT_LEADS[0]


# ----------------------------------------------------------------------- HRV features

FEATURE_NAMES = [
    "hr_mean", "hr_std", "hr_min", "hr_max",
    "rr_mean_ms", "sdnn_ms", "rmssd_ms", "pnn50", "cvrr",
    "n_beats", "qrs_amplitude", "detect_lead", "baseline_power",
]


def hrv_features(peaks: np.ndarray, record: np.ndarray, lead_idx: int,
                 raw_lead: np.ndarray) -> dict:
    """Rate, variability and quality features from one record's R-peak series.

    RMSSD and CVRR (not pNN50) are the features that carry atrial fibrillation: AF shows up as
    beat-to-beat irregularity rather than as an unusual mean rate.
    """
    feats = {k: np.nan for k in FEATURE_NAMES}
    feats["n_beats"] = float(len(peaks))
    feats["detect_lead"] = float(lead_idx)
    feats["baseline_power"] = baseline_power_ratio(raw_lead)
    feats["qrs_amplitude"] = float(np.percentile(np.abs(record[lead_idx]), 99))

    if len(peaks) < 3:                      # too few beats to speak of a rate
        return feats
    rr = np.diff(peaks) / FS                # seconds
    rr = rr[(rr > 0.25) & (rr < 3.0)]       # 20-240 bpm; anything outside is a detector error
    if len(rr) < 2:
        return feats

    inst_hr = 60.0 / rr
    feats["hr_mean"] = float(60.0 / rr.mean())
    feats["hr_std"] = float(inst_hr.std())
    feats["hr_min"] = float(inst_hr.min())
    feats["hr_max"] = float(inst_hr.max())
    feats["rr_mean_ms"] = float(rr.mean() * 1000)
    feats["sdnn_ms"] = float(rr.std(ddof=1) * 1000)
    d = np.diff(rr)
    feats["rmssd_ms"] = float(np.sqrt(np.mean(d ** 2)) * 1000)
    feats["pnn50"] = float(np.mean(np.abs(d) > 0.05))
    feats["cvrr"] = float(rr.std(ddof=1) / rr.mean())
    return feats
