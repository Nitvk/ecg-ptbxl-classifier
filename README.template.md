# 12-Lead ECG Cardiac Classifier

**Nithilan Vinoth Kumar**

A signal-processing and deep-learning pipeline over [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/),
the standard clinical benchmark for ECG machine learning: {{records_used}} ten-second 12-lead
recordings from {{n_patients}} patients. Raw waveforms are filtered for baseline wander and muscle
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
| Logistic regression | {{n_features}} heart-rate features | {{lr_auc}} | {{lr_ap}} | {{lr_f1}} | {{lr_sens}} | {{lr_spec}} |
| Random forest | {{n_features}} heart-rate features | {{rf_auc}} | {{rf_ap}} | {{rf_f1}} | {{rf_sens}} | {{rf_spec}} |
| **1D CNN** | **raw 12 × 1000 waveform** | **{{cnn_auc}}** | **{{cnn_ap}}** | **{{cnn_f1}}** | **{{cnn_sens}}** | **{{cnn_spec}}** |

Test fold 10 ({{test_n}} recordings, {{test_pos}} abnormal), never touched during training or model
selection. Operating points were chosen on the validation fold by Youden's J, not on the test fold.

The gap between the feature models and the CNN is the point of the project. Heart rate and its
variability describe *rhythm* and carry {{lr_auc}}–{{rf_auc}} AUC on their own, but most PTB-XL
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

{{class_balance_sentence}}

Two points of precision, because the distinction is easy to blur:

* This is **normal vs. abnormal ECG**, not normal vs. abnormal *rhythm*. PTB-XL treats rhythm
  statements (sinus rhythm, atrial fibrillation, bradycardia…) as a separate annotation axis from
  diagnostic statements. Rhythm labels are used in this project only to validate the beat detector
  (below), never as the training target.
* {{dropped_sentence}} A record with no diagnostic statement cannot be called normal or abnormal,
  and filing it under either label would contaminate that class.

## Pipeline

### 1. Signal conditioning — `src/signal_processing.py`

Zero-phase Butterworth filtering, 0.5–40 Hz, then robust scaling. Three decisions worth defending:

* **Zero-phase, not causal.** `sosfiltfilt` runs the filter forwards and backwards, so group delay
  cancels exactly. A causal filter delays the signal, and the delay is frequency-dependent, which
  distorts the ST segment — the very thing that separates MI and STTC from normal. The test suite
  demonstrates this: the same filter run causally moves the R peak {{causal_shift}}, while the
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
{{fallback_sentence}}

### 3. Features

{{n_features}} features per record: mean, SD, minimum and maximum instantaneous heart rate; mean RR
interval, SDNN, RMSSD, pNN50 and the coefficient of variation of RR; beat count; QRS amplitude; and
the pre-filter baseline-power ratio as a signal-quality indicator. RMSSD and CVRR are the atrial
fibrillation carriers — AF presents as beat-to-beat irregularity, not as an unusual mean rate.

Heart rate was measurable in {{hr_measured}} of {{records_used}} records ({{hr_fail}} had too few
clean beats); median detected rate {{median_hr}} bpm.

## Validating the detector against cardiologists

A beat detector that is never checked is a liability. PTB-XL has no R-peak ground truth, so the
check uses something independent: the rhythm statements that cardiologists assigned to each record.
The detector never saw them.

| rhythm statement | n | median detected rate |
|---|---|---|
{{validation_rows}}

{{validation_sentence}}

RMSSD behaves the same way: {{rmssd_sentence}} This is the expected signature of atrial fibrillation,
recovered from timing alone.

![detector validation](figures/fig3_hr_validation.png)

## Why the split is patient-stratified

PTB-XL ships a `strat_fold` column: ten folds, assigned so that **every recording from one patient
sits in the same fold**, with folds 9 and 10 reviewed by a human cardiologist. This project uses
folds 1–8 for training, 9 for validation and model selection, and 10 for the reported test numbers —
and asserts patient-disjointness at runtime rather than trusting the documentation.

This matters more than it sounds. {{n_patients}} patients produced {{records_used}} recordings, so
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
residual 1D convolution ({{widths}} channels, stride 2 each), global average pooling over time, and a
single logit. {{cnn_params}} parameters.

Global *average* pooling rather than flattening is deliberate: it makes the classifier invariant to
where in the ten-second strip an abnormality appears, and the recording window starts at an
arbitrary point in the cardiac cycle. Residual connections let fine QRS-scale detail survive the
pooling that rhythm-scale context needs. Training used AdamW with one-cycle learning-rate scheduling,
positive-class weighting for the {{abnormal_pct}} abnormal prevalence, gradient clipping, and early
stopping on validation ROC-AUC with the best epoch restored — {{best_epoch_sentence}}

## Reproducing

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
# PTB-XL 1.0.3, 1.8 GB; only the 100 Hz records and the CSVs are needed
curl -L -o data/raw/ptb-xl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
unzip -q data/raw/ptb-xl.zip '*/records100/*' '*/*.csv' -d data/raw/extracted
./.venv/bin/python tests/test_signal_processing.py     # 12 checks on synthetic signals
./.venv/bin/python train.py --data data/raw
```

Everything is seeded ({{seed}}) and cached: filtered waveforms and the feature table are written to
`data/processed/`, so a second run skips straight to training. Total wall time on an M-series Mac:
{{wall_min}} minutes, of which the CNN is {{cnn_min}}.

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
