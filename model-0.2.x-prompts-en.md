# Prompts for the next iterations (after 0.2.2, baseline LB 74316 / holdout 31992)

Lessons already learned (do not re-test): dense CDF stack > 4-threshold stack (0.0.8); the
w-weighted-median decision rule beats the plain median by ~3.5k WMAE but a standalone quantile
grid is weaker than the blend in location (0.0.9); NN adds diversity, gamma=0.2 (0.2.1);
residuals of the strong blend contain NO learnable LOCATION structure (0.2.2).

Prompt D is the priority: it combines the proven decision rule (0.0.9) with the proven champion
location (0.2.1), and it only needs the SPREAD of residuals — which 0.2.2 never tested.

---

# PROMPT D (priority) — Decision-Rule Post-Processing of the Champion Blend (alpha-0.2.3)

```
Run my commands in a new folder alpha-0.2.3. The result should be a submission CSV file,
which I will send to the competition.

You are a Kaggle Grandmaster specializing in tabular ML and decision theory.

You are given:
1. The champion pipeline (model-0.2.1/0.2.2): blend 0.8 * (tree blend from 0.0.8: two
   LightGBM + XGBoost with dense-CDF stacked features) + 0.2 * (residual MLP with entity
   embeddings, 9-quantile head). Holdout (June 2024) WMAE = 31992, leaderboard ~74320.
2. train.csv, test.csv (separator ';', decimal ','), feature_description.csv.
3. Two established facts from previous iterations:
   FACT A: the metric weight w is an EXACT V-shaped function of the target (R^2 = 1.000),
   minimum near 80k, rising to ~2.0 for high incomes. Therefore the WMAE-optimal prediction
   per client is the w(y)-weighted median of the conditional distribution p(y|x), which sits
   ABOVE the plain median in the right tail.
   FACT B (from model-0.2.2): residuals of the champion blend contain no learnable location
   structure — every corrector of E[r|x] converged to zero.

CORE IDEA. FACT B killed location correctors, but the weighted-median shift does not need
location structure. It needs the SPREAD: for a client with a wide conditional distribution,
the w-weighted median sits noticeably above the blend prediction; for a narrow one it
coincides with it. Spread (heteroscedasticity) is strongly learnable — error variance
obviously depends on income level, city, data completeness. So: model the DISTRIBUTION of
residuals around the champion prediction, then apply the exact decision rule from 0.0.9 to
that distribution. This gives the champion's location plus the decision rule's tail shift —
the combination 0.0.9 could not reach because its standalone quantile grid was weak.

Do not tune hyperparameters of the champion. Do not add features to the champion. This is
pure post-processing; the champion remains frozen.

Tracking table for every experiment:
Experiment | Holdout WMAE | vs 31992 | Runtime | Keep/Discard

================================================== STAGE 0. FROZEN CHAMPION ARTIFACTS

1. Reproduce the 0.2.1 final pipeline. Confirm holdout WMAE = 31992 (+-0.5%).
2. Produce THREE prediction sets and save to disk:
   a) OOF predictions on Jan-May: 5-fold CV inside Jan-May (random folds are acceptable
      here because all folds are from the same period; keep fold indices fixed with seed).
      Every row of Jan-May gets a prediction from models that never saw it. This includes
      re-doing the internal stacked features fold-safely per fold — reuse the existing
      fold-safe machinery from 0.0.8.
   b) Holdout predictions on June from models trained on all Jan-May (this already exists).
   c) Test predictions from the full-train retrain (already exists as the 0.2.1 submission).
3. Fit the exact w(y) curve on ALL train rows: piecewise-linear interpolation of w vs
   target after sorting (it is deterministic, R^2=1.000, so a lookup table with ~500 knots
   is exact). Wrap as a vectorized function w_hat(y).

================================================== STAGE 1. RESIDUAL SPREAD MODEL

Define r = y - champion_oof_prediction on Jan-May.

1. Train LightGBM quantile regressors on r for alphas
   [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]
   (13 models). NO sample weights (FACT A is handled analytically later; using w here
   would double-count it).
2. Feature set: the champion's top-40 features by SHAP, PLUS champion_prediction itself,
   PLUS the 6 dense-CDF features from 0.0.8 (E[y], conditional median, S(150k), S(300k),
   S(500k), uncertainty width) — the width feature is exactly the heteroscedasticity signal
   this stage needs. All stacked inputs must be the fold-safe versions.
3. Moderate fixed params for all 13 models (e.g. 800 trees, lr 0.05, num_leaves 63,
   min_data_in_leaf 100, early stopping on pinball loss on a 10% split). Do NOT tune
   per-quantile.
4. Predict the 13 residual quantiles for holdout June and (later) test. Per client,
   enforce monotonicity by sorting.
5. Diagnostic (report, do not skip): on holdout, empirical coverage of each residual
   quantile. Also report the correlation between the predicted interquartile width and
   |actual residual| — if this correlation is < 0.15, spread is not learnable either,
   and you should report an honest negative result and stop after Stage 3 sanity checks.

================================================== STAGE 2. CONFORMAL SPREAD CALIBRATION

Quantile models are usually overconfident. Calibrate on holdout June — but to avoid
using the holdout twice, do it with an inner time split:

1. Re-run Stage 1 training on Jan-Apr only, calibrate the spread on May: find a single
   multiplicative factor s applied to centered quantiles (q_alpha - q_0.5) * s + q_0.5
   such that empirical coverage of the 0.05-0.95 interval on May is 90%. Grid s in
   [0.8, 3.0] step 0.05.
2. Freeze s. All later evaluation on June uses this pre-committed s. Report coverage
   on June before/after calibration.

================================================== STAGE 3. DECISION RULE AND SHRINKAGE

For each client build the discrete conditional distribution:
  atoms y_k = clip(champion_prediction + calibrated_residual_quantile_k, 20000, 1500000),
  mass_k = the alpha gap each atom represents (0.02 and 0.98 anchor the tails).

1. Compute the w-weighted median c*: the smallest y_k where the cumulative sum of
   mass_k * w_hat(y_k) reaches half of the total. Vectorize with numpy.
2. The final prediction uses shrinkage toward the champion:
   final = champion + lambda * (c* - champion), lambda grid 0.0 ... 1.0 step 0.05 on June.
3. Additionally clip the shift: (c* - champion) clipped to
   [-0.10 * champion, +0.35 * champion] before shrinkage (asymmetric because the correct
   shift is upward in the tail). Test with and without the clip.
4. Compare on June, overall and per decile of TRUE target:
   (a) champion (31992)
   (b) champion + full shift (lambda=1)
   (c) champion + best-lambda shift
   (d) control: the best simple multiplicative tail calibration
       (factor k on predictions > 150k, k grid 1.00-1.20) — the decision rule must beat
       this cheap baseline to justify its complexity; if it does not, keep the cheap one.
5. Expected signature of success: gains concentrated in target deciles 9-10, no losses
   in deciles 1-2. If gains appear in the middle deciles instead, something is
   miscalibrated — investigate before keeping.

================================================== STAGE 4. FINAL SUBMISSION

1. Retrain everything on all Jan-June: champion full-train (exists), residual quantile
   models on full-train OOF residuals (re-generate OOF over Jan-June with the same 5-fold
   scheme), apply the frozen s and the chosen lambda.
2. Apply the rule to test predictions, clip to [20000, 1500000].
3. Submission CSV matching sample_submission.csv exactly (same ids, order, separator).
4. Report: tracking table, coverage tables, per-decile comparison, chosen s and lambda,
   and an explicit statement of how much of the gain came from the decision rule versus
   the cheap tail calibration control.

================================================== QUALITY REQUIREMENTS

- The champion is frozen: no retraining with new features, no hyperparameter changes.
- No sample weight w anywhere in the residual quantile models.
- Every stacked input fold-safe; calibration constants (s, lambda) committed before
  touching the final holdout evaluation where specified.
- No Optuna, no pseudo-labeling.
- If the honest conclusion is negative (spread not learnable), deliver the report saying
  so with numbers — that is a valid outcome, do not force a fake improvement.
```

---

# PROMPT E — Strengthen the Diversity Portfolio (alpha-0.2.4)

```
Run my commands in a new folder alpha-0.2.4. The result should be a submission CSV file,
which I will send to the competition.

You are a Kaggle Grandmaster specializing in ensembling for tabular data.

You are given:
1. The champion (0.2.1): 0.8 * tree-blend (0.0.8) + 0.2 * residual-MLP with entity
   embeddings. Holdout June WMAE = 31992, LB ~74320.
2. train.csv, test.csv (';', decimal ','), feature_description.csv.
3. Known facts: NN solo is 6.4% worse than trees but decorrelated enough that gamma=0.2
   helps; residual correctors are dead (0.2.2); CatBoost was tried once in 0.0.3 with a
   near-default setup and discarded — that early test is NOT conclusive for the current
   feature set.

GOAL: the blend gains came from diversity, so buy more diversity. Three independent
workstreams; each is judged ONLY by blend holdout WMAE against 31992. Run them in order,
keep what wins, the blend at each step becomes the new reference.

Tracking table:
Experiment | Solo WMAE | Blend WMAE | vs current best | Keep/Discard

================================================== STAGE 0. BASELINE

Reproduce 0.2.1: tree-blend predictions, NN predictions (5 seeds averaged), blend, confirm
31992 on June. Save all component predictions (OOF Jan-May, June, test) to disk.

================================================== STAGE 1. UPGRADE THE NN (three additive experiments, measure each separately)

1a. FEED THE STACK TO THE NN: add the 6 dense-CDF features from 0.0.8 (fold-safe versions)
    to the NN numeric inputs. The trees already have them; the NN currently does not —
    it must relearn income structure from raw features. Retrain 5 seeds, report solo and
    blend WMAE.
1b. SELF-SUPERVISED PRETRAINING: pretrain the same architecture (without the quantile head)
    on train+test rows combined with masked-feature reconstruction: randomly mask 15% of
    numeric inputs (replace with 0 and set the is_missing indicator), reconstruct them with
    MSE; categoricals: mask embedding to <MASK> token, predict category with CE, only for
    the 6 categorical columns. 30 epochs. Then attach the quantile head and fine-tune on
    train as in 0.2.1 (lower lr 3e-4 for the pretrained body). This uses test FEATURES only
    (transductive), never test labels — legal. Report solo and blend.
1c. MORE SEEDS + EMA: 10 seeds instead of 5, and keep an exponential moving average of
    weights (decay 0.999) as the inference model per seed. Cheap, usually +small.

Keep the best NN configuration (combinations allowed if each part helped).

================================================== STAGE 2. THIRD MODEL FAMILY: CATBOOST REVISITED

Rationale: CatBoost's ordered target statistics handle the high-cardinality categoricals
(dp_ewb_last_organization, dp_ewb_last_employment_position, addrref, city_smart_name)
natively — the very columns the LightGBM pipeline pruned and the NN consumes via
embeddings. A third error pattern is plausible.

1. Features: the champion's ~120-137 numeric set + ALL categorical columns passed as
   cat_features (no manual encoding). Loss: MAE (Quantile:alpha=0.5) with sample weights w
   — consistent with how the trees are trained in this project.
2. Fixed sensible params, NO Optuna: iterations 3000, learning_rate 0.03, depth 8,
   l2_leaf_reg 5, early stopping 100 on June for the exploratory run; for the fold-safe
   OOF version use the inner 10% split for early stopping. 3 seeds averaged.
3. Report: solo WMAE, Pearson correlation of June residuals vs tree-blend and vs NN
   (interesting only if < 0.9 against both), and blend WMAE.

================================================== STAGE 3. BLEND OPTIMIZATION

1. GLOBAL CONVEX WEIGHTS over available components {tree-blend, best NN, CatBoost}:
   optimize on Jan-May OOF with Nelder-Mead on weighted MAE (weights w), constraints:
   non-negative, sum to 1 (optimize in softmax parametrization). Evaluate once on June.
2. SEGMENT-WISE WEIGHTS (careful, high overfit risk): split clients into 3 groups by the
   blend prediction (< 90k, 90-200k, > 200k), fit the convex weights per group on OOF,
   shrink each group's weights halfway toward the global weights, evaluate on June.
   Keep only if it beats global weights.
3. Also test log-space blending (blend log predictions, then exp). One line, sometimes
   helps with multiplicative errors.

================================================== STAGE 4. FINAL SUBMISSION

Retrain every kept component on all Jan-June, apply the chosen weights, clip to
[20000, 1500000], write the submission CSV matching sample_submission.csv exactly.
Report the tracking table, residual correlation matrix of all components, final weights,
per-decile comparison vs 31992.

================================================== QUALITY REQUIREMENTS

No Optuna. No pseudo-labels (masked pretraining on test features is allowed, test labels
do not exist anyway). Fold-safe stacked inputs everywhere. Judge by blend, not solo.
OpenMP note from 0.2.1 applies: import order + KMP flag + torch on MPS with CPU threads
disabled if everything runs in one notebook.
```

---

# PROMPT F (cheap side-bet) — Align Training with the Test Horizon (alpha-0.2.5)

```
Run my commands in a new folder alpha-0.2.5. The result should be a submission CSV file.

You are a Kaggle Grandmaster. Champion: 0.2.1, holdout June WMAE 31992, LB ~74320.
Known: adversarial AUC train-vs-test is 0.99 (strong feature drift), test is Jul-Nov 2024,
train Jan-Jun 2024, later train months have more rows (Jan 7k ... Jun 16k). The target
scale is stable across months; the drift lives in the features.

Test TWO cheap training-level hypotheses. Everything else stays identical to the champion
tree pipeline (do not touch the NN).

HYPOTHESIS 1: RECENCY WEIGHTING. Test months are 1-5 months after the train window, so
recent train months should matter more.
1. Multiply each row's training sample weight by rho^(months_before_latest), i.e. for
   validation runs trained on Jan-May: May gets rho^0, Jan gets rho^4.
2. Choose rho on TWO time splits to avoid overfitting a single month:
   split A: train Jan-Apr, validate May; split B: train Jan-May, validate June.
   Grid rho in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]. Pick the rho that is best on average and
   not worse on either split. rho=1.0 means the hypothesis failed — report and move on.
3. Note: training already uses sample_weight=w; multiply the two weights.

HYPOTHESIS 2: SOFT MIXTURE OF EXPERTS OVER INCOME SEGMENTS. The metric weight is V-shaped,
so the low and high tails dominate; a single model compromises on the middle.
1. Using the fold-safe survival features from 0.0.8, define soft segment probabilities:
   p_low = 1 - S(55k), p_high = S(150k), p_mid = 1 - p_low - p_high (clip at 0).
2. Train three experts = same LightGBM config as champion trees, but each with sample
   weights w * p_segment (soft emphasis, all rows still participate).
3. Combine: prediction = p_low * expert_low + p_mid * expert_mid + p_high * expert_high.
4. Evaluate on June solo and blended with the champion (beta grid 0.0-0.5 step 0.05).

Evaluate each hypothesis independently against 31992, keep winners, retrain kept
configuration on Jan-June, blend into the champion exactly as in 0.2.1 (frozen gamma=0.2
for the NN, unless a quick beta re-check on June says otherwise), clip to
[20000, 1500000], write the submission CSV. Standard tracking table and per-decile report.
No Optuna, no pseudo-labeling, honest negative results are acceptable outcomes.
```

---

## Execution order and expectations

D first — it is the only prompt with a new *idea* rather than more firepower: it revives the
proven +3.5k decision-rule effect (0.0.9) on top of the champion's location, and FACT B does not
forbid it because it needs spread, not location. Realistic gain: −50…−200 LB points if residual
spread is learnable (check the Stage 1 diagnostic early). E second — mechanical but reliable;
pretraining (1b) and CatBoost (Stage 2) are the two bets most likely to move the blend. F is a
half-day side-bet; rho and MoE occasionally give surprising free points and both die quickly if
wrong.
