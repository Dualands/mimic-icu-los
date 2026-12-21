# Predicting a prolonged ICU stay from the first 24 hours (MIMIC-IV demo)

A learning project in clinical machine learning: a leakage-safe, patient-grouped, honestly evaluated pipeline,
built on the 100-patient MIMIC-IV demo so it can later run unchanged on full MIMIC-IV.

> **The demo has 100 patients. Every number below tests the method, not the clinical question.**

## Question
Using only data available in the **first 24 hours** of an ICU stay, can we predict whether the stay will last **more than 3 days**?
Useful for bed planning and early escalation. Chosen over mortality because the demo has too few deaths (15) to model.

## Cohort
- Unit of analysis: one ICU stay (`icustays`).
- Excluded **by design**: stays shorter than 24 h. The model predicts at 24 h, so a patient who died or left before then can't be predicted.
- Cohort flow: **140 stays (100 patients) → 23 excluded < 24 h (2 of them ICU deaths) → 117 stays (88 patients); 55 (47%) lasted > 3 days.**

## Outcome switch
Set `OUTCOME` in the notebook's setup cell:

| `OUTCOME` | Outcome = 1 when | Stays |
|---|---|---|
| `los_gt3` (default, demo headline) | ICU LOS > 3 days | 117 |
| `composite` (planned primary for full MIMIC-IV) | died during the ICU stay or LOS > 3 days | 117 |
| `sensitivity` | LOS > 3 days, early deaths (ICU death with LOS ≤ 3 days) excluded | 116 |

Death during the ICU stay = `deathtime` in [`intime`, min(`outtime + 6h`, next ICU stay's `intime` in the same admission)). Outcome columns are dropped from the features, with an assert.

## Features (14), first 24 h only
- **Demographics:** age at ICU admission, sex, emergency/urgent admission.
- **Vitals** (`chartevents`, `intime` to `intime + 24h`, mean): heart rate, MAP (arterial, falling back to cuff), respiratory rate, SpO2, temperature (°F converted to °C).
- **Labs** (`labevents`, `intime − 6h` to `intime + 24h`, worst value): max creatinine, WBC, glucose, potassium; min haemoglobin; mean sodium.
- Every itemid is checked against `d_items` / `d_labitems` in the notebook.
- Nothing recorded after `intime + 24h` is used (leakage rule).

## Methods
- Logistic regression in a pipeline (median imputation → scaling → model), so the test folds never leak into preprocessing.
- **GroupKFold (5 folds) on `subject_id`**: a patient's stays are never split across training and testing.
- **Headline model:** regularisation strength C chosen by **nested** grouped CV (inner 4-fold search on Brier score). A fixed C=0.5 model and an age-only model are comparisons.
- Calibration plot, Brier score and Brier skill score (vs always predicting the base rate).
- **95% CIs by cluster bootstrap** (2,000 resamples of patients, not stays), paired across models.
- Subgroups: sex, and age < 65 vs ≥ 65.

## Results (`los_gt3`, out-of-fold, 95% bootstrap CI)

| Model | AUROC | Brier | Brier skill |
|---|---|---|---|
| **Nested-CV LR (headline)** | 0.47 [0.35, 0.59] | 0.255 [0.24, 0.27] | −0.03 [−0.09, 0.01] |
| LR, C = 0.5 | 0.49 [0.38, 0.60] | 0.307 [0.26, 0.35] | −0.23 [−0.44, −0.05] |
| Age only | 0.36 [0.25, 0.47] | 0.261 [0.25, 0.27] | −0.05 [−0.11, −0.03] |
| Base rate (always 47%) | n/a | 0.249 | 0 (reference) |

- **No model discriminates better than chance** on this sample.
- Strong regularisation fixes calibration (Brier close to the base rate, and significantly better than C = 0.5) but can't create signal.
- Age-only's AUROC below 0.5 is a known artefact of cross-validating a feature with no signal (its in-sample AUROC is 0.51), not evidence that age is protective.
- **Other outcomes give the same picture.** Headline AUROC: composite 0.49 [0.38, 0.61], sensitivity 0.48 [0.36, 0.60]; Brier skill −0.04 and −0.03.
- Subgroup AUROCs (headline): female 0.33, male 0.59, < 65 0.48, ≥ 65 0.46. The male−female gap's CI excludes 0, but given the no-signal artefact, multiple comparisons and no refitting in the bootstrap, it is a hypothesis for full MIMIC-IV, not a finding.

## Limitations (full list in notebook section 6)
- 117 stays, single centre (BIDMC, Boston), shifted dates; internal validation only.
- LOS depends on bed availability and discharge policy, not just illness; early deaths count as "short" stays.
  Planned for full MIMIC-IV: primary outcome = death during the ICU stay (`deathtime` from `intime` to min(`outtime + 6h`, next ICU stay's `intime` in the same admission): 6 h for charting lag, capped so a death belongs to one stay) **or** ICU LOS > 3 days.
  Sensitivity analysis: LOS > 3 days, excluding only early deaths (death during the ICU stay with LOS ≤ 3 days, the only deaths misclassified as "short").
- Few, crude features (no GCS, ventilation, vasopressors, diagnoses); median imputation without missingness indicators.
- Bootstrap resamples predictions without refitting, so CIs are, if anything, too narrow.

## Logistic regression from scratch
[`logreg_from_scratch/`](logreg_from_scratch/) has a NumPy-only logistic regression (sigmoid, cross-entropy, gradient descent, L2, gradient check), checked against scikit-learn on the same 117-stay cohort: coefficients match to 3 decimal places. [`explainer.md`](logreg_from_scratch/explainer.md) links every line to the maths.

## How to run
1. Get the **MIMIC-IV Clinical Database Demo v2.2** from PhysioNet and unzip it into `mimic-iv-clinical-database-demo-2.2/` in this folder.
2. `pip install -r requirements.txt`
3. Open `mimic_icu_los_project.ipynb` and run all cells (about 30 s).

**Before committing** (once per clone), register the output-stripping filter named in `.gitattributes`,
so notebook outputs (which can contain patient rows) never enter git:
```
git config filter.stripoutput.clean "jupyter nbconvert --ClearOutputPreprocessor.enabled=True --to notebook --stdin --stdout --log-level=ERROR"
git config filter.stripoutput.smudge cat
git config filter.stripoutput.required true
```

For full MIMIC-IV (credentialed access required), point `DATA_DIR` at the full dataset; the code is unchanged.

## Data
No MIMIC data is included in this repository (the data folder is in `.gitignore`). Access is through [PhysioNet](https://physionet.org/) under its data use terms.
