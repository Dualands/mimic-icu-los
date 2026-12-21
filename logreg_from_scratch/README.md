# Logistic regression from scratch (NumPy) on the MIMIC-IV demo

Predicts an ICU stay longer than 3 days from first-24 h data, with a logistic regression written from scratch, then checks it against scikit-learn.

| File | What it does |
|---|---|
| `logreg.py` | The model: sigmoid, cross-entropy loss, gradient, gradient descent, optional L2, gradient check. NumPy only. |
| `compare.py` | Patient-level split, fits both models, AUROC, Brier score, calibration plot, coefficients side by side, repeated CV. |
| `build_features_meds.py` | Builds a feature table from the MIMIC-IV demo in MEDS format. Skip it if you already have a feature CSV. |
| `explainer.md` | Every line linked to the maths, results, and 5 questions. |
| `results/` | `metrics.json`, `coefficients.csv`, `loss_and_calibration.png`. Summary numbers only, no patient rows. |

## Run
```bash
pip install numpy pandas scikit-learn matplotlib pyarrow
python build_features_meds.py <meds_data_dir> features.csv   # or use your own CSV
python compare.py features.csv results/
```
The feature CSV needs `subject_id`, `los_gt_3d` (0/1) and the columns in `FEATURES` at the top of `compare.py`.

## Data
MIMIC-IV Clinical Database Demo (100 patients), PhysioNet, open access under the Open Database License (ODbL). This run used the PhysioNet "MIMIC-IV demo in MEDS" release. No patient-level data is stored in this folder; `features.csv` stays local and should be in `.gitignore`.

## Caveat
100 patients is a learning exercise, not a valid model. See `explainer.md`.
