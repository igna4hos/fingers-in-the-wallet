# model-0.0.8 — Detailed English Prompts (A, B, C)

Three independent prompts in the style of the 0.0.7 prompt. B is the priority.

---

# PROMPT B (priority) — Weighted-Median Decision Rule over a Conditional Distribution

```
Run my commands in a new folder alpha-0.0.8b. The result should be a submission
CSV file in the required format, which I will send to the competition.

You are a Kaggle Grandmaster specializing in tabular machine learning and
decision theory.

You are given:
1. The previous best solution notebook (model-0.0.7): LightGBM with MAE loss,
   stacked classifier features (P(income > 75/150/300/500k) and D_cdf_income),
   a weighted blend LGBM-129 + LGBM-137 + XGB-137, time-based validation
   (train Jan-May 2024, holdout June 2024). Best leaderboard score ~74493.
2. train.csv and test.csv (separator ';', decimal ','), feature_description.csv.

Your goal is NOT to rebuild the solution and NOT to tune hyperparameters.
Your goal is to change WHAT the model predicts, based on the following
verified empirical fact.

================================================== KEY INSIGHT (already verified on train, do not skip)

The metric is WMAE with per-observation weight w. On train, w is an almost
deterministic V-shaped function of the target:

  target decile      1     2     3     4     5     6     7     8     9     10
  mean w          0.73  0.64  0.53  0.41  0.31  0.19  0.05  0.20  0.65  1.98
  std within bin  0.02  0.03  0.03  0.03  0.03  0.04  0.03  0.09  0.19  0.57

Minimum near 80k. The top decile carries 35% of total metric weight, the
bottom two deciles carry 24%.

Consequence: for one client, the expected loss is E[w(y) * |y - c|] over the
conditional distribution p(y|x). The minimizer c* is the w(y)-WEIGHTED MEDIAN
of p(y|x), not the plain median that MAE training produces. Because w(y) rises
to ~2.0 for high incomes, the optimal prediction is shifted UP in the right
tail. This mathematically explains the "systematic underestimation of rich
clients" found in model-0.0.6, and replaces the manual tail hacks with an
exact decision rule.

================================================== STAGE 0. BASELINE AND VERIFICATION

1. Reproduce the 0.0.7 baseline: load its final feature set (~120-137
   features), retrain or reload its blend, confirm holdout WMAE matches the
   known baseline within 0.5%. All later comparisons are against this number.
2. Verify the key insight yourself:
   - Sort train by target, plot w vs target.
   - Fit w_hat(y): isotonic regression separately on the decreasing branch
     (y < 80k) and the increasing branch (y > 80k); or a monotone spline per
     branch. Find the exact branch split point by grid search minimizing MSE.
   - Report R^2 of w_hat(y) on train. If R^2 > 0.90, the approach is valid,
     proceed. If not, stop and report — the rest of this prompt depends on it.
3. Save w_hat as a simple callable (piecewise-linear lookup table is fine).

Create the experiment tracking table:
Experiment | Holdout WMAE | vs baseline | Runtime | Keep/Discard

================================================== STAGE 1. CONDITIONAL DISTRIBUTION p(y|x)

Build a quantile model of income, NOT a point model.

1. Use the exact 0.0.7 feature set and preprocessing. Do not invent features.
2. Train LightGBM quantile regressors (objective='quantile') on a grid of
   alphas: [0.05, 0.10, ..., 0.90, 0.95] plus tail refinement
   [0.965, 0.98, 0.99]. That is ~22 models.
3. CRITICAL: train these models WITHOUT sample_weight=w. The weighting is
   handled analytically in Stage 2. Using w both in training and in the
   decision rule double-counts it — this is the single most likely bug.
4. Use the same time-based split (Jan-May train, June holdout). Moderate
   shared hyperparameters for all quantile models (e.g., 1500 trees,
   lr 0.03, num_leaves 127, early stopping on pinball loss). Do NOT tune
   per-quantile.
5. For each client, collect the 22 quantile predictions and enforce
   monotonicity by sorting them (rearrangement). Clip each to
   [20000, 1500000].
6. Sanity check on holdout: empirical coverage of each quantile
   (share of y below predicted q_alpha should be near alpha, within ~3-5 pts).
   Report a coverage table. If coverage is badly off in the tail, recalibrate
   alphas via isotonic regression on holdout coverage (conformal-style shift).

================================================== STAGE 2. DECISION RULE

For each client, approximate p(y|x) by a discrete distribution:
atoms y_k = monotonized quantile predictions, equal probability mass except
use the alpha spacing as mass (mass_k proportional to the alpha gap the atom
represents).

Compute the weighted median:
  c* = the smallest y_k such that
       cumulative sum of mass_k * w_hat(y_k) >= 0.5 * total sum.

Implement it vectorized (numpy, O(K) per client). Also compute for comparison:
  - plain median (alpha=0.5 prediction),
  - weighted mean  sum(mass_k * w_hat(y_k) * y_k) / sum(mass_k * w_hat(y_k))
    (this is NOT optimal for WMAE, include only as a diagnostic),
  - a smoothed weighted median: linear interpolation between the two
    straddling atoms instead of taking the smallest one.

Clip all outputs to [20000, 1500000].

================================================== STAGE 3. VALIDATION

On the June holdout compare, in one table, overall WMAE and WMAE per target
decile (deciles of TRUE target):

  (a) baseline 0.0.7 blend
  (b) plain median from Stage 1 (checks quantile model quality alone)
  (c) weighted median c*  <- the main result
  (d) smoothed weighted median
  (e) blend: beta * c* + (1 - beta) * baseline, beta grid 0.0 ... 1.0 step 0.05
  (f) multiplicative transfer: baseline * (c* / plain_median), i.e. apply the
      tail-correction factor learned by the decision rule to the stronger
      point model. Clip the factor to [0.8, 1.6] before applying.

Expected pattern if everything works: (c) or (f) beats (a) mainly in deciles
9-10 (35% of metric mass) and does not lose in deciles 1-2 (24%). If (b) is
much worse than (a) overall, the quantile model is too weak — increase trees
or borrow the stacked CDF features from 0.0.7 into the quantile models and
retrain (they are legal features, just keep them fold-safe).

Keep the best variant by holdout WMAE.

================================================== STAGE 4. FINAL SUBMISSION

1. Retrain the winning configuration on ALL train months (Jan-June) with the
   same hyperparameters and the alpha calibration learned in Stage 1.
2. Apply the decision rule to test.csv, clip to [20000, 1500000].
3. Write the submission CSV matching sample_submission.csv exactly
   (same column names, same id order, same separator).
4. Final report: the experiment table, the per-decile comparison, R^2 of
   w_hat(y), quantile coverage table, and 3 sentences on why the approach
   works or where it failed.

================================================== QUALITY REQUIREMENTS

- Never use w as a training sample weight anywhere in this notebook.
- All stacked/auxiliary features must be fold-safe (OOF in time order).
- Every experiment gets a row in the tracking table with a Keep/Discard
  decision justified by a number.
- Runtime budget: the full quantile grid should train in well under a few
  hours; if not, subsample trees, not quantiles in the tail.
- Do not add pseudo-labeling, do not add new features beyond what is
  specified, do not run Optuna.
```

---

# PROMPT A — Evolution of 0.0.7: Dense CDF, Residual Corrector, WMAE Calibration

```
Run my commands in a new folder alpha-0.0.8a. The result should be a
submission CSV file, which I will send to the competition.

You are a Kaggle Grandmaster specializing in tabular machine learning.

You are given:
1. The previous best solution (model-0.0.7, leaderboard ~74493): LightGBM
   MAE with sample weights w, stacked features from 4 income-threshold
   classifiers (75/150/300/500k) combined into D_cdf_income, P(rich)
   interaction features, weighted blend LGBM-129 + LGBM-137 + XGB-137.
   Validation: train Jan-May 2024, holdout June 2024.
2. train.csv, test.csv (separator ';', decimal ','), feature_description.csv.

Your goal is NOT to rebuild the solution. Treat 0.0.7 as the baseline,
reproduce its holdout WMAE first, and then run THREE independent targeted
experiments. Each experiment is evaluated against the baseline on the June
holdout. Keep only what improves WMAE. Do not run Optuna. Do not do
pseudo-labeling.

Tracking table (fill after every experiment):
Experiment | Holdout WMAE | vs baseline | Runtime | Keep/Discard

================================================== STAGE 0. REPRODUCE BASELINE

Load the 0.0.7 pipeline, retrain, confirm holdout WMAE within 0.5% of the
known value. Save its OOF and holdout predictions to disk — Stages 2 and 3
need them.

================================================== STAGE 1. DENSE CDF (replaces the 4-threshold stack)

Hypothesis: 4 thresholds give a crude CDF; the tail (35% of metric mass)
needs finer resolution.

1. Thresholds: [40k, 55k, 70k, 90k, 115k, 150k, 200k, 250k, 300k, 400k,
   500k, 700k, 1000k] — 13 binary classifiers P(income > t). Deliberately
   dense above 150k.
2. Train each as LightGBM binary classifier, fold-safe: 5 chronological
   folds over Jan-May; each row's feature value comes from a model that
   never saw that row. Holdout June gets predictions from models trained
   on all of Jan-May. Moderate fixed params (800 trees, lr 0.05,
   num_leaves 63, early stopping).
3. Per client, monotonize the 13 probabilities as a survival function
   S(t) = P(y > t) using isotonic regression (S must be non-increasing in t).
4. Build features from the monotonized CDF:
   - E[y] via trapezoid integration of S(t) over [20k, 1500k]
     (add S(20k)=1, S(1500k)=0 as anchors)
   - conditional median: interpolated t where S(t) = 0.5
   - S(150k), S(300k), S(500k) kept as-is
   - uncertainty width: t(S=0.25) - t(S=0.75) interpolated
5. Replace the old D_cdf_income / P(rich) features with these six, retrain
   the main 0.0.7 models, compare on holdout. Also try keeping BOTH old and
   new features. Record both results.

================================================== STAGE 2. SECOND-LEVEL RESIDUAL CORRECTOR

Hypothesis: the blend has systematic residual structure it cannot express.

1. Target: r = y - blend_oof_prediction. Train LightGBM MAE with sample
   weights w on r, using ONLY: top-30 features of the main model (by SHAP),
   blend prediction itself, and the Stage 1 uncertainty features.
   Fold-safe OOF as usual.
2. Corrected prediction: blend + alpha * corrector. Grid alpha in
   0.0 ... 1.0 step 0.1 on holdout. Also test applying the corrector only
   where |corrector| > its own 60th percentile (sparse correction).
3. Keep the best alpha only if holdout WMAE improves; otherwise discard.

================================================== STAGE 3. MONOTONE WMAE CALIBRATION (cheapest experiment, run it regardless)

Hypothesis: a global monotone remap of predictions can fix residual tail bias
without touching any model.

1. On OOF predictions build g: y_hat -> y as a piecewise-linear monotone
   function with knots at prediction quantiles
   [0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995].
2. Optimize knot y-values with Nelder-Mead minimizing weighted MAE (weights
   w) on OOF, with monotonicity enforced (optimize positive increments).
3. Evaluate g(holdout predictions) vs raw. Also test the trivial variant:
   single multiplicative factor k applied only where y_hat > 150k, k grid
   1.00 ... 1.25 step 0.01.
4. Keep if improved. Calibration must be fitted on OOF only, never on holdout.

================================================== STAGE 4. incomeValue RATIO MODEL (bonus, small)

incomeValue (self-declared income) is filled for ~83% of rows, corr 0.40
with target.

1. On rows with incomeValue present, train an auxiliary fold-safe LightGBM
   predicting ratio = y / incomeValue (clip ratio to [0.2, 5] before
   training).
2. New feature: incomeValue * ratio_hat where incomeValue is present, NaN
   otherwise. Add to main model, retrain, compare. Keep/discard by holdout.

================================================== STAGE 5. FINAL ASSEMBLY

1. Combine all KEPT experiments, retrain the full pipeline on Jan-June,
   apply kept calibration (refit on full-train OOF).
2. Clip predictions to [20000, 1500000].
3. Produce submission CSV matching sample_submission.csv exactly.
4. Final report: tracking table, per-target-decile WMAE of baseline vs final,
   list of kept components.

================================================== QUALITY REQUIREMENTS

Every decision justified by a holdout number. Fold-safety for every stacked
feature. No Optuna, no pseudo-labeling, no new random feature combinations
outside the specified stages.
```

---

# PROMPT C — Neural Network with Entity Embeddings as a Diversity Source

```
Run my commands in a new folder alpha-0.0.8c. The result should be a
submission CSV file, which I will send to the competition.

You are a Kaggle Grandmaster specializing in deep learning for tabular data.

You are given:
1. The previous best solution (model-0.0.7, leaderboard ~74493): a
   LightGBM/XGBoost blend with time-based validation (train Jan-May 2024,
   holdout June 2024). Its holdout and test predictions are available or
   reproducible.
2. train.csv, test.csv (separator ';', decimal ','), feature_description.csv.

GOAL: the current blend contains only gradient-boosted trees — their errors
are highly correlated. Build ONE neural network whose errors are DECORRELATED
from the trees, then blend. The NN does not need to beat the trees solo;
it needs to be close enough (within ~3-5% holdout WMAE) and different.
That is the success criterion — judge everything by the BLEND score.

================================================== STAGE 0. BASELINE ARTIFACTS

Reproduce or load 0.0.7 holdout + test predictions. Confirm baseline holdout
WMAE. Tracking table as usual:
Experiment | Holdout WMAE (solo NN) | Blend WMAE | vs baseline | Keep/Discard

================================================== STAGE 1. PREPROCESSING (do this carefully, it decides everything)

Numeric features:
1. Start from the ~120-137 selected features of 0.0.7 (they survived drift
   pruning — do not re-expand).
2. For every numeric feature: add a binary is_missing indicator, then impute
   with the train median.
3. Transform with QuantileTransformer(output_distribution='normal')
   (RankGauss) fitted on train+test combined WITHOUT the target — this is
   legal and stabilizes the known temporal feature drift.

Categorical features (this is the new information trees cannot fully use):
4. Columns: city_smart_name, adminarea, addrref, dp_ewb_last_organization,
   dp_ewb_last_employment_position, gender, and any other object columns.
5. Merge categories with < 50 train occurrences into a <RARE> token; unseen
   test categories map to <RARE>.
6. Learnable embedding per column: dim = min(32, round(2 * cardinality**0.5)).

Target: model log(y). All losses in log space; invert with exp at the end.

================================================== STAGE 2. ARCHITECTURE

MLP with residual blocks (or TabM if a maintained implementation is
available in the environment; do not spend more than 30 minutes on
dependencies — the plain MLP is fine):

  input = concat(numeric, all embeddings)
  3 blocks: Linear(512) -> BatchNorm -> GELU -> Dropout(0.25) -> residual
  then Linear(256) -> GELU
  HEAD: multi-quantile — predict 9 quantiles
        alphas = [0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95]
        enforce monotonicity: predict q_0.05 plus 8 non-negative increments
        via softplus, cumulative sum gives all quantiles.
  LOSS: mean pinball loss over the 9 alphas, in log space,
        NO sample weights w in the loss.

================================================== STAGE 3. TRAINING

- AdamW, lr 1e-3, cosine decay to 1e-5, weight_decay 1e-4, batch 1024,
  max 100 epochs.
- Early stopping on holdout WMAE of the point prediction (quantile 0.5,
  exponentiated, clipped to [20000, 1500000]), patience 10.
- Train 5 seeds, average the predicted quantiles across seeds, then take
  the point prediction.
- Point prediction: quantile 0.5. If the weighted-median decision rule from
  experiment alpha-0.0.8b exists in the repo, ALSO compute the w-weighted
  median over the 9 quantiles and compare — use whichever is better on
  holdout.

================================================== STAGE 4. EVALUATION AND BLEND

1. Report solo NN holdout WMAE. Target: within +5% of baseline. If it is
   more than +10% worse, iterate ONCE on capacity/epochs, then accept
   whatever you have.
2. Error decorrelation check: Pearson correlation between NN holdout
   residuals and baseline holdout residuals. Report it. If > 0.9 the NN adds
   nothing — say so honestly and stop.
3. Blend: gamma * NN + (1 - gamma) * baseline, gamma grid 0.0 ... 0.5 step
   0.05, pick by holdout WMAE. Also test blending in log space.
4. Keep the blend only if it beats the baseline.

================================================== STAGE 5. FINAL SUBMISSION

1. Retrain the NN (5 seeds) on all Jan-June data with the epoch count found
   by early stopping (average of the 5 stopped epochs, no holdout now).
2. Blend with the 0.0.7 full-train test predictions using the chosen gamma.
3. Clip to [20000, 1500000], write submission CSV matching
   sample_submission.csv exactly.
4. Final report: tracking table, residual correlation, chosen gamma,
   per-target-decile WMAE comparison.

================================================== QUALITY REQUIREMENTS

- Reproducibility: fix all seeds, log library versions.
- No sample weights w in the NN loss.
- No new feature engineering beyond specified preprocessing.
- Judge success by BLEND holdout WMAE, not solo score.
- GPU optional; the MLP must also train on CPU in reasonable time
  (subsample epochs if needed).
```

---

## Execution order

Run B first (attacks 59% of the metric mass with an exact decision rule; Stages 0-1 are cheap and immediately tell you if it works via the R^2 and coverage checks). A in parallel — three safe independent bets on top of the current champion. C last — most expensive, but the only source of genuinely new signal (high-cardinality embeddings), and it reuses B's decision rule for free.
