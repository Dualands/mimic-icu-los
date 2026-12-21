# Logistic regression from scratch: line by line

The whole model is four ideas. Each code line below maps to one of them.

| Idea | Maths | Where |
|---|---|---|
| Linear score | z = Xw + b | `X @ self.w + self.b` |
| Squash to a probability | p = σ(z) = 1 / (1 + e^(−z)) | `sigmoid` |
| Measure how wrong | L = −(1/n) Σ [y log p + (1−y) log(1−p)] + (λ/2)‖w‖² | `bce_loss` |
| Step downhill | w ← w − η ∂L/∂w, b ← b − η ∂L/∂b | `fit` loop |

## `logreg.py`

### `sigmoid(z)`
- `np.clip(z, -500, 500)`: e^(−z) overflows for very negative z. Clipping changes nothing real, since σ(±500) is already 0 or 1 to machine precision.
- `1.0 / (1.0 + np.exp(-z))`: the sigmoid. Maps any number to (0, 1). z = 0 gives 0.5; z is the **log-odds**, log(p / (1−p)).

### `bce_loss(y, p, w, lam)`
- `eps = 1e-12` and `np.clip(p, eps, 1 - eps)`: log(0) is −∞. Clipping keeps the loss finite if the model is ever certain and wrong.
- `data_loss = -np.mean(y*np.log(p) + (1-y)*np.log(1-p))`: binary cross-entropy. For a patient who stayed > 3 days (y = 1) only −log p counts, so predicting p = 0.1 costs 2.3 and p = 0.9 costs 0.1. It is the negative log-likelihood of a Bernoulli model, so minimising it is maximum likelihood.
- `l2 = 0.5 * lam * np.sum(w ** 2)`: L2 penalty (λ/2)‖w‖². Pulls weights towards 0 to reduce overfitting. The ½ makes its derivative a clean λw. The bias b is not penalised, because shrinking it would only bias the base rate.

### `gradients(X, y, p, w, lam)`
- `error = p - y`: the key result you derive on paper. ∂Lᵢ/∂zᵢ = pᵢ − yᵢ, because σ'(z) = σ(z)(1 − σ(z)) cancels the 1/p and 1/(1−p) from the log terms.
- `grad_w = X.T @ error / n + lam * w`: chain rule, ∂z/∂w = x. Xᵀ(p − y) sums each feature times each patient's error; /n makes it an average; λw is the derivative of the L2 term.
- `grad_b = np.mean(error)`: ∂z/∂b = 1, so the bias gradient is just the average error.

### `LogisticRegressionScratch.__init__`
- `lr`: learning rate η, the step size. Too big and the loss bounces or blows up; too small and it crawls.
- `n_iter`: maximum steps. `tol`: stop early once the loss changes by less than this, meaning we are at the bottom.
- `lam`: λ. 0 means plain maximum likelihood.

### `fit(X, y)`
- `self.w = np.zeros(...)`, `self.b = 0.0`: start with every prediction at 0.5. Zeros are fine here because the loss is **convex** (one bowl, one bottom), so the start point does not change the answer.
- `p = sigmoid(X @ self.w + self.b)`: forward pass. One probability per ICU stay.
- `loss = ...; self.loss_history.append(loss)`: record the loss so you can plot it going down (`results/loss_and_calibration.png`, left).
- `grad_w, grad_b = gradients(...)`: which direction is uphill.
- `self.w -= self.lr * grad_w` and `self.b -= ...`: move the other way. This is the whole of gradient descent.
- `if ... abs(prev - loss) < self.tol: break`: converged.

### `predict_proba` and `predict`
- `predict_proba`: σ(Xw + b) with the learned w and b.
- `predict`: turns probabilities into 0/1 at a threshold (0.5 by default). AUROC ignores the threshold; it only uses the ranking of probabilities.

### `gradient_check(...)`
- Nudges each weight up and down by h and measures (L(w+h) − L(w−h)) / 2h, the slope by brute force.
- Returns the biggest gap between that and the formula in `gradients`. On this run it was 6 × 10⁻¹⁰, so the calculus is right.

## `compare.py` (the lines that matter)
- `GroupShuffleSplit(... groups=df.subject_id)`: split by **patient**, not by stay. 88 patients have 117 stays; if one patient's two stays were split across train and test, the model would partly be tested on someone it has seen.
- `prepare()`: missing values filled with the **train** median, then each feature scaled to mean 0, sd 1 using **train** statistics. Using test statistics would leak information. Scaling also means each coefficient is "change in log-odds per 1 SD of that feature", so they are comparable, and gradient descent converges much faster.
- `lam = 1.0 / (C * len(ytr))`: scikit-learn minimises C·Σ(log loss) + ½‖w‖². Divide by C·n and you get our loss with λ = 1/(C·n). That is why the two models agree to 3 decimal places.
- `StratifiedGroupKFold` repeated 10 times: 50 different patient-level splits, to show how much AUROC moves with only 100 patients.
- `calibration_curve(..., n_bins=4)`: groups test stays by predicted risk and compares predicted vs observed rate. Only 4 bins because there are 31 test stays.
- `odds_ratio_per_1sd = exp(coef)`: a coefficient of 0.86 for WBC means e^0.86 ≈ 2.4 times the odds of a > 3 day stay per 1 SD higher max WBC, holding the other features fixed.

## Results (MIMIC-IV demo, MEDS version)
117 ICU stays ≥ 24 h, 88 patients, 47% stayed > 3 days. Test set 31 stays.

| | From scratch | scikit-learn |
|---|---|---|
| Test AUROC | 0.531 | 0.531 |
| Test Brier score | 0.276 | 0.276 |
| Brier if you always predict the train base rate | 0.250 | 0.250 |
| AUROC, 10 × 5-fold CV (mean ± sd, range) | 0.61 ± 0.11 (0.25–0.81) | same |
| Largest difference in any predicted probability | 0.00003 | |

Coefficients match to 3 decimal places (`results/coefficients.csv`).

**What this means.** The from-scratch code is correct: it reproduces scikit-learn. The *model* is not useful: on the test split it ranks barely better than a coin and its Brier score is worse than just predicting the average. Across 50 splits AUROC swings from 0.25 to 0.81, which is what 100 patients does. Treat this as a learning exercise, not a valid clinical model. It needs the full MIMIC-IV (tens of thousands of stays) and external validation before any number means anything.

## Five questions you should be able to answer
1. Why does ∂L/∂z simplify to p − y? Derive it from L = −[y log σ(z) + (1−y) log(1−σ(z))].
2. Why can we start the weights at zero and still find the best answer, when that would fail for a neural network?
3. Why do we standardise with the training set's mean and SD, and what goes wrong if we use the whole dataset's?
4. The WBC coefficient is 0.86 on standardised data. What does that mean in odds, and why can't you read it as "high WBC causes long ICU stays"?
5. The two models have identical AUROC. Why does that prove the code works but say nothing about whether the model is any good? What would you need to trust it?

<details><summary>Short answers</summary>

1. dL/dp = −y/p + (1−y)/(1−p); dp/dz = p(1−p). Multiply: −y(1−p) + (1−y)p = p − y.
2. The loss is convex, so every path downhill ends at the same minimum. A neural net's loss is not convex, and zero weights make every hidden unit identical (symmetry), so they never learn different things.
3. Test data must stay unseen. Using its statistics leaks information about the test set into training and makes results look better than they would on new patients.
4. Each 1 SD higher max WBC multiplies the odds of a > 3 day stay by about 2.4, holding the other seven features fixed. It is an association in 86 stays, could be confounded (e.g. sepsis drives both), and its uncertainty is huge.
5. Matching sklearn checks the maths and code. Model quality needs a big enough sample, a held-out test set, calibration, and ideally external validation on a different hospital.
</details>
