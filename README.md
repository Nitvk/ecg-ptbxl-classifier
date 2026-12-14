# 12-Lead ECG Cardiac Classifier

**Nithilan Vinoth Kumar**

A signal-processing and deep-learning pipeline over [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/),
the standard clinical benchmark for ECG machine learning: 21,388 ten-second 12-lead
recordings from 18,617 patients. Raw waveforms are filtered for baseline wander and muscle
noise, beats are located with a Pan-Tompkins detector written from scratch, heart-rate variability
features are derived from the beat timing, and three models are compared on the same
patient-stratified split — two on the hand-built features, one 1D convolutional network on the raw
twelve channels.

**[Open the interactive demo](https://nitvk.github.io/ecg-ptbxl-classifier/demo/)** — eleven real recordings from the held-out test
fold: switch between the raw and filtered waveform, show the detected beats, and read the
network's verdict beside the cardiologist's, including two cases it gets wrong.

## Result

| model | input | ROC-AUC | PR-AUC | F1 | sensitivity | specificity |
|---|---|---|---|---|---|---|
| Logistic regression | 12 heart-rate features | 0.689 | 0.763 | 0.627 | 0.542 | 0.747 |
| Random forest | 12 heart-rate features | 0.710 | 0.775 | 0.616 | 0.506 | 0.810 |
| **1D CNN** | **raw 12 × 1000 waveform** | **0.920** | **0.950** | **0.851** | **0.800** | **0.889** |

Test fold 10 (2,158 recordings, 1,246 abnormal), never touched during training or model
selection. Operating points were chosen on the validation fold by Youden's J, not on the test fold.

The gap between the feature models and the CNN is the point of the project. Heart rate and its
variability describe *rhythm* and carry 0.689–0.710 AUC on their own, but most PTB-XL
abnormality is *morphological* — ST deviation, Q waves, bundle-branch block, hypertrophy — and none
of that is visible in beat timing. The CNN reads the waveform itself and recovers it.

## The clinical question, stated honestly

PTB-XL annotates each record with SCP-ECG statements, which `scp_statements.csv` maps to five
diagnostic superclasses: NORM, MI (myocardial infarction), STTC (ST/T change), CD (conduction
disturbance) and HYP (hypertrophy). The target here is binary:

```
0 = normal      the record's only diagnostic superclass is NORM
1 = abnormal    any other diagnostic superclass is present
```

That leaves 9,069 normal and 12,319 abnormal recordings (57.6% abnormal), so the task is close to balanced and ROC-AUC is a fair primary metric; PR-AUC is reported alongside it anyway.

Two points of precision, because the distinction is easy to blur:

* This is **normal vs. abnormal ECG**, not normal vs. abnormal *rhythm*. PTB-XL treats rhythm
  statements (sinus rhythm, atrial fibrillation, bradycardia…) as a separate annotation axis from
  diagnostic statements. Rhythm labels are used in this project only to validate the beat detector
  (below), never as the training target.
* 411 of the 21,799 published records carry no diagnostic statement at all and are dropped. A record with no diagnostic statement cannot be called normal or abnormal,
  and filing it under either label would contaminate that class.

## Pipeline

### 1. Signal conditioning — `src/signal_processing.py`

Zero-phase Butterworth filtering, 0.5–40 Hz, then robust scaling. Three decisions worth defending:

* **Zero-phase, not causal.** `sosfiltfilt` runs the filter forwards and backwards, so group delay
  cancels exactly. A causal filter delays the signal, and the delay is frequency-dependent, which
  distorts the ST segment — the very thing that separates MI and STTC from normal. The test suite
  demonstrates this: the same filter run causally moves the R peak 10 ms late, while the
  zero-phase version leaves it on the same sample.
* **No 50 Hz notch.** These are the 100 Hz records, so Nyquist is 50 Hz and the anti-alias filter
  applied during PTB-XL's own downsampling has already removed European mains interference. A 50 Hz
  notch here would sit exactly at Nyquist and accomplish nothing. The 40 Hz low-pass — the AHA
  diagnostic bandwidth for adults — removes EMG noise instead.
* **One scale per record, not per lead.** Each lead is centred on its own median, then the whole
  record is divided by a single record-wide interquartile range. Scaling each lead by its own
  standard deviation would normalise away the *relative* amplitudes between leads, and those ratios
  are precisely what hypertrophy and axis deviation consist of. The IQR rather than the SD, because
  one motion artefact inflates the SD of a ten-second strip.

Measured effect on a synthetic record carrying 1 mV of wander: the share of power below 0.5 Hz falls
from 0.926 to 0.0039, a 238× reduction, while QRS peak-to-peak amplitude changes by under 1%.

### 2. QRS detection — Pan-Tompkins with search-back

Band-pass 5–15 Hz (where QRS energy concentrates), differentiate, square, then integrate over a
150 ms moving window — one QRS width. Peaks are taken above a threshold set at 35% of the 98th
percentile of the integrated signal, which is robust to a lone artefact spike that a plain maximum
would follow, with a 250 ms refractory period (a 240 bpm physiological ceiling).

Two refinements matter:

* **Search-back.** Where an interval runs more than 1.66× the running median, that gap is re-scanned
  at half threshold. Without it a single low-amplitude beat halves the reported rate.
* **Sub-sample peak refinement.** At 100 Hz one sample is 10 ms, which is coarse next to beat-to-beat
  variability of a few milliseconds. Fitting a parabola to the three samples around each peak
  recovers most of that resolution; on a perfectly regular synthetic rhythm it brings measured RMSSD
  down to 0.6 ms, where whole-sample timing would floor it at 10 ms.

Detection runs on lead II, falling back to lead I and then V5 if fewer than four beats are found.
Lead II sufficed for 21,194 records; 194 needed a fallback lead.

### 3. Features

12 features per record: mean, SD, minimum and maximum instantaneous heart rate; mean RR
interval, SDNN, RMSSD, pNN50 and the coefficient of variation of RR; beat count; QRS amplitude; and
the pre-filter baseline-power ratio as a signal-quality indicator. RMSSD and CVRR are the atrial
fibrillation carriers — AF presents as beat-to-beat irregularity, not as an unusual mean rate.

Heart rate was measurable in 21,382 of 21,388 records (6 had too few
clean beats); median detected rate 71.18 bpm.

## Validating the detector against cardiologists

A beat detector that is never checked is a liability. PTB-XL has no R-peak ground truth, so the
check uses something independent: the rhythm statements that cardiologists assigned to each record.
The detector never saw them.

| rhythm statement | n | median detected rate |
|---|---|---|
| sinus bradycardia (SBRAD) | 635 | 49 bpm (IQR 46–52) |
| sinus rhythm (SR) | 16,729 | 70 bpm (IQR 63–80) |
| sinus arrhythmia (SARRH) | 772 | 70 bpm (IQR 62–78) |
| sinus tachycardia (STACH) | 818 | 108 bpm (IQR 104–114) |
| atrial fibrillation (AFIB) | 1,450 | 86 bpm (IQR 72–104) |
| atrial flutter (AFLT) | 24 | 138 bpm (IQR 101–148) |

The detector was given no labels, yet records a cardiologist called bradycardic measure a median 49 bpm and tachycardic ones measure 108 bpm. The 60 and 100 bpm clinical cut-offs fall where the annotations say they should, which is independent evidence that the rate measurement is sound rather than merely self-consistent.

RMSSD behaves the same way: median RMSSD is 187 ms in atrial fibrillation against 21 ms in sinus rhythm, a 9.0× difference. This is the expected signature of atrial fibrillation,
recovered from timing alone.

![detector validation](figures/fig3_hr_validation.png)

## Why the split is patient-stratified

PTB-XL ships a `strat_fold` column: ten folds, assigned so that **every recording from one patient
sits in the same fold**, with folds 9 and 10 reviewed by a human cardiologist. This project uses
folds 1–8 for training, 9 for validation and model selection, and 10 for the reported test numbers —
and asserts patient-disjointness at runtime rather than trusting the documentation.

This matters more than it sounds. 18,617 patients produced 21,388 recordings, so
many patients appear two or three times. Split those rows at random and the same patient's heart
lands on both sides of the split. A model can then score well by recognising an individual —
their particular QRS shape, their electrode placement — rather than by recognising disease, and the
test score reports that recognition as if it were diagnosis. A random split inflates the number and
the inflation is invisible, because nothing in the metrics says the model is identifying people.
The published folds remove that failure mode, which is why clinical ECG benchmarks are reported on
them and why cross-paper comparisons are only meaningful on the same split.

## Figures

| | |
|---|---|
| ![preprocessing](figures/fig1_preprocessing.png) | **fig1** Raw against filtered on a record the annotators flagged for baseline drift, with the lead II spectrum showing where the wander lives. |
| ![R peaks](figures/fig2_rpeak_detection.png) | **fig2** Detected beats on the strip and the resulting RR interval series. |
| ![validation](figures/fig3_hr_validation.png) | **fig3** Measured rate against the cardiologists' rhythm statements — the detector validation above. |
| ![ROC](figures/fig4_roc_curves.png) | **fig4** ROC and precision-recall for all three models on test fold 10. |
| ![training](figures/fig5_training_confusion.png) | **fig5** CNN learning curve and its confusion matrix at the chosen operating point. |

## The network

`src/models.py`. Twelve input channels into a 150 ms-wide first kernel, then four stages of
residual 1D convolution (64/128/192/256 channels, stride 2 each), global average pooling over time, and a
single logit. 3,286,913 parameters.

Global *average* pooling rather than flattening is deliberate: it makes the classifier invariant to
where in the ten-second strip an abnormality appears, and the recording window starts at an
arbitrary point in the cardiac cycle. Residual connections let fine QRS-scale detail survive the
pooling that rhythm-scale context needs. Training used AdamW with one-cycle learning-rate scheduling,
positive-class weighting for the 58% abnormal prevalence, gradient clipping, and early
stopping on validation ROC-AUC with the best epoch restored — the best of 12 epochs was epoch 6 at validation ROC-AUC 0.9332.

## Reproducing

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
# PTB-XL 1.0.3, 1.8 GB; only the 100 Hz records and the CSVs are needed
curl -L -o data/raw/ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
unzip -q data/raw/ptb-xl.zip '*/records100/*' '*/*.csv' -d data/raw/extracted
./.venv/bin/python tests/test_signal_processing.py     # 12 checks on synthetic signals
./.venv/bin/python train.py --data data/raw
```

Everything is seeded (7) and cached: filtered waveforms and the feature table are written to
`data/processed/`, so a second run skips straight to training. Total wall time on an M-series Mac:
6 minutes, of which the CNN is 5 minutes.

```
ecg/
├── train.py                     entry point: all six stages
├── src/
│   ├── ptbxl_data.py            records, labels, official folds, leakage assertions
│   ├── signal_processing.py     filters, Pan-Tompkins detector, HRV features
│   ├── models.py                1D residual CNN and its training loop
│   └── figures.py               the five report figures
├── tests/test_signal_processing.py
├── figures/                     fig1-fig5 at 200 DPI
└── results/                     results.json, metrics_table.csv, ecgnet.pt
```

## Limitations

1. **0.5 Hz is above the diagnostic standard.** The ACC/AHA diagnostic recommendation for ST
   analysis is a 0.05 Hz high-pass; 0.5 Hz is the monitoring corner. It removes wander far more
   effectively, at the cost of flattening some genuine ST deviation — which is evidence the MI and
   STTC classes depend on. A 0.05 Hz corner, or median-filter baseline estimation, would be the
   first thing to try next.
2. **100 Hz loses the high-frequency QRS.** The 500 Hz records are in the same download. Pacemaker
   spikes and QRS notching live above 50 Hz and are simply absent here.
3. **Binary collapse discards most of the label.** Five diagnostic superclasses and 71 statements
   become one bit. A multi-label head over the five superclasses is the natural extension and is
   what the published PTB-XL benchmarks actually report.
4. **One split, one seed.** Results come from the single official fold assignment. The honest
   version reports mean and spread over the ten folds in rotation; that costs ten times the training
   and was out of scope here.
5. **Reported performance is not clinical performance.** PTB-XL is one institution's data
   (Schiller AG devices, 1989–1996, largely German patients). Device, electrode placement and
   population all shift across sites, and ECG models are known to degrade under that shift.
6. **The labels are annotations, not outcomes.** They record what a cardiologist wrote about the
   trace, not what was true of the patient.

## References

1. Wagner P. et al. *PTB-XL, a large publicly available electrocardiography dataset.* Scientific
   Data 7, 154 (2020).
2. Goldberger A. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), e215 (2000).
3. Pan J., Tompkins W. J. *A Real-Time QRS Detection Algorithm.* IEEE Transactions on Biomedical
   Engineering BME-32(3), 230–236 (1985).
4. Strodthoff N. et al. *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.*
   IEEE Journal of Biomedical and Health Informatics 25(5), 1519–1528 (2021).
5. Kligfield P. et al. *Recommendations for the Standardization and Interpretation of the
   Electrocardiogram, Part I.* Circulation 115(10), 1306–1324 (2007).

Data: PTB-XL is distributed by PhysioNet under the Creative Commons Attribution 4.0 licence. It is
not redistributed here; `train.py` reads a local copy.
