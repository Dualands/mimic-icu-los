"""Fit the from-scratch model and scikit-learn on the same split, then compare them.

Usage: python compare.py <features_csv> <results_dir>
The CSV needs: subject_id, los_gt_3d (0/1) and the feature columns listed below.
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from logreg import LogisticRegressionScratch, gradient_check

FEATURES = ["age", "heart_rate_mean", "resp_rate_mean", "spo2_min", "map_mean",
            "temp_max_c", "creatinine_max", "wbc_max"]
OUTCOME = "los_gt_3d"
SEED = 42
# scikit-learn 1.10+ renames C to alpha (= 1/C) and warns; C still works and older versions need it.
warnings.filterwarnings("ignore", category=FutureWarning)


def prepare(train, test):
    """Fill gaps with the TRAIN median, then standardise with TRAIN mean/sd (no leakage)."""
    med = train[FEATURES].median()
    Xtr, Xte = train[FEATURES].fillna(med), test[FEATURES].fillna(med)
    mu, sd = Xtr.mean(), Xtr.std(ddof=0)
    return ((Xtr - mu) / sd).to_numpy(), ((Xte - mu) / sd).to_numpy()


def fit_both(Xtr, ytr, C=1.0):
    # sklearn minimises  C * sum(log loss) + 0.5*||w||^2.
    # Divide by C*n and you get our loss with lam = 1 / (C * n).
    lam = 1.0 / (C * len(ytr))
    scratch = LogisticRegressionScratch(lr=0.1, n_iter=50000, lam=lam, tol=1e-12).fit(Xtr, ytr)
    sk = LogisticRegression(C=C, max_iter=10000, tol=1e-10).fit(Xtr, ytr)
    return scratch, sk


def main(csv, out):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(csv)

    # 1. One split by PATIENT (a patient's stays all land on the same side)
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
                          .split(df, groups=df.subject_id))
    train, test = df.iloc[tr_idx], df.iloc[te_idx]
    Xtr, Xte = prepare(train, test)
    ytr, yte = train[OUTCOME].to_numpy(), test[OUTCOME].to_numpy()

    scratch, sk = fit_both(Xtr, ytr)
    p_scratch, p_sk = scratch.predict_proba(Xte), sk.predict_proba(Xte)[:, 1]

    gc = gradient_check(Xtr, ytr, np.random.default_rng(SEED).normal(size=len(FEATURES)),
                        0.1, scratch.lam)

    # 2. Repeated 5-fold CV by patient, to show how much AUROC jumps around on 100 patients
    cv_auc = {"scratch": [], "sklearn": []}
    for rep in range(10):
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        for a, b in folds.split(df, df[OUTCOME], groups=df.subject_id):
            Xa, Xb = prepare(df.iloc[a], df.iloc[b])
            ya, yb = df.iloc[a][OUTCOME].to_numpy(), df.iloc[b][OUTCOME].to_numpy()
            if len(set(yb)) < 2:
                continue
            s, k = fit_both(Xa, ya)
            cv_auc["scratch"].append(roc_auc_score(yb, s.predict_proba(Xb)))
            cv_auc["sklearn"].append(roc_auc_score(yb, k.predict_proba(Xb)[:, 1]))

    metrics = {
        "n_stays": int(len(df)), "n_patients": int(df.subject_id.nunique()),
        "n_train_stays": int(len(train)), "n_test_stays": int(len(test)),
        "outcome_rate_train": round(float(ytr.mean()), 3),
        "outcome_rate_test": round(float(yte.mean()), 3),
        "gradient_check_max_abs_diff": float(gc),
        "scratch_iterations": len(scratch.loss_history),
        "test_auroc": {"scratch": round(roc_auc_score(yte, p_scratch), 3),
                       "sklearn": round(roc_auc_score(yte, p_sk), 3)},
        "test_brier": {"scratch": round(brier_score_loss(yte, p_scratch), 3),
                       "sklearn": round(brier_score_loss(yte, p_sk), 3),
                       "predict_base_rate": round(brier_score_loss(yte, np.full(len(yte), ytr.mean())), 3)},
        "max_abs_prob_diff_scratch_vs_sklearn": float(np.max(np.abs(p_scratch - p_sk))),
        "cv_auroc_10x5fold": {k: {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3),
                                  "min": round(float(np.min(v)), 3), "max": round(float(np.max(v)), 3)}
                              for k, v in cv_auc.items()},
    }
    with open(f"{out}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    coefs = pd.DataFrame({"feature": ["intercept"] + FEATURES,
                          "scratch": np.r_[scratch.b, scratch.w],
                          "sklearn": np.r_[sk.intercept_, sk.coef_[0]]})
    coefs["odds_ratio_per_1sd"] = np.exp(coefs.scratch)
    coefs.round(4).to_csv(f"{out}/coefficients.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(scratch.loss_history)
    ax[0].set(xscale="log", xlabel="gradient descent step", ylabel="training loss",
              title="Loss going down")
    for name, p in [("from scratch", p_scratch), ("scikit-learn", p_sk)]:
        frac, mean_pred = calibration_curve(yte, p, n_bins=4, strategy="quantile")
        ax[1].plot(mean_pred, frac, "o-", label=name)
    ax[1].plot([0, 1], [0, 1], "k--", label="perfect")
    ax[1].set(xlabel="predicted probability", ylabel="observed fraction > 3 days",
              title=f"Calibration on test set (n={len(yte)} stays)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{out}/loss_and_calibration.png", dpi=120)

    print(json.dumps(metrics, indent=2))
    print(coefs.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
