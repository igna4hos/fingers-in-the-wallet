# PROMPT — alpha-0.3.0 (final): Variance Reduction, Ensemble of Champions, One Tail Bet

Operator context. The forensic results changed the game: the target is honest, clients do
not repeat, the compass is as good as 8-9 points allow, and — critically — an EXACT
reproduction of the champion scored 74266.46 vs the champion's 74220.95, i.e. the LB
itself has ~30-50 points of pure retrain-seed noise. Most remaining ideas are smaller than
that. The rational endgame is therefore: (1) stop betting on single retrain draws — reduce
variance by seed-bagging, (2) ensemble every good pipeline the project already produced,
(3) place exactly ONE substantive new bet — the 300k+ undocumented segment from the error
map — with a diagnostic that first checks the bet is not a statistical ghost.

```
Run my commands in a new folder alpha-0.3.0. Final deliverables: exactly two files —
a self-contained alpha-0.3.0.ipynb (runs top to bottom; OpenMP fix: KMP flag, lightgbm
before torch, torch CPU threads off) and submission.csv.

You are a Kaggle Grandmaster closing out a competition: your speciality is squeezing the
final reliable points through variance control and disciplined ensembling, and not losing
the existing score to noise.

You are given:
1. train.csv, test.csv (';', decimal ','), feature_description.csv.
2. The frozen champion model-0.2.8 (LB 74220.95): tree-blend (2x LightGBM + XGBoost) on
   the fold-safe CDF-13 stack + 6 H2 constraint features, NN diversifier (10 seeds),
   gamma 0.2. Full code exists.
3. The V2 compass (importance-weighted WMAE via adversarial density ratio), Spearman 0.741,
   20/28 pairs on 8 points. Add the 9th point (0.2.10: LB 74266.46 — an exact champion
   reproduction) and note what it means: identical code differs by ~45 LB points across
   retrains. Acceptance threshold for NEW ideas stays 3 x noise (~113 on V2). Variance
   reduction measures (Stage 2) are exempt from the threshold — they must merely not be
   worse on the compass, because reducing seed variance cannot lower the expected score.
4. Established facts:
   F1: w = b * |log(y / 86977)|, right slope 2.5x steeper — truly-rich clients dominate
       the metric; the champion trains with exact w as sample weight, so it already
       approximates the per-x weighted median (0.2.3's zero post-hoc shift confirms this).
   F2: Error map: the 5 worst cells are all true-income 300k+, systematically
       underestimated; the single worst cell (24.5% of weighted error) is 300k+ clients
       with NO official employment data (ILS/EWB/payout blocks missing) but a full digital
       footprint.
   F3: Closed directions: ratio features, stack injection, decay drops, recency weighting,
       residual location correctors, provenance/identity exploits, blend-weight and gamma
       repricing (twice rejected at -44..-47, sub-threshold), pseudo-labeling, Optuna.

Tracking table as usual:
Experiment | Finding | Proxy-val | vs champion | Keep/Discard

================================================== STAGE 0. BASELINE

Reproduce 0.2.8, save all component predictions. Rebuild the compass with 9 points,
re-measure the noise floor (3 tree retrains), restate the threshold explicitly.

================================================== STAGE 1. THE TAIL BET — BUT DIAGNOSE THE GHOST FIRST

The error map conditions on TRUE income, and "underestimation of high true y" is partly
regression to the mean — even a Bayes-optimal predictor shows it. Before building anything:

1.1 RELIABILITY DIAGNOSTIC. On champion OOF predictions, bin clients by PREDICTED income
    (12 bins, log-spaced) and compute mean signed residual per bin, with bootstrap CIs.
    Do it overall AND separately for the undocumented subpopulation (no-ILS/EWB/payout
    pattern) vs documented.
    - If the undocumented group shows significantly positive bias conditional on
      PREDICTION (model predicts 150k, truth averages 190k) while documented does not,
      the F2 signal is real exploitable bias -> proceed to 1.2.
    - If bias conditional on prediction is ~0 everywhere, F2 was regression to the mean;
      SKIP 1.2-1.3 entirely, write one honest paragraph, and put the whole budget into
      Stages 2-3. This diagnostic is one hour and prevents a wasted iteration.

1.2 SUBPOPULATION EXPERT (only if 1.1 shows real bias). The undocumented clients' income
    is expressed through different features (spending, limits, digital footprint), and a
    model trained on the mixed population averages them with salaried clients. Train the
    FULL champion tree pipeline (same CDF-13 stack machinery, same hyperparameters, fold-safe)
    on the undocumented subpopulation only (expect ~15-30k rows; if < 10k, widen the
    pattern definition to "ILS block missing"). Prediction for undocumented clients:
    delta-blend eta * expert + (1 - eta) * champion, eta grid 0.0-1.0 step 0.1 on OOF,
    evaluated once on the compass. Documented clients keep champion predictions untouched.

1.3 ASYMMETRIC GATE VARIANT (cheap fallback if 1.2 is too weak alone): within the
    undocumented group only, where the champion's own uncertainty is high (use the
    CDF-stack interquartile width already computed), test a small multiplicative uplift
    k on predictions, k grid 1.00-1.15 step 0.01 tuned on OOF, one compass evaluation.
    Gate strictly by the threshold; this is the modern replacement of the 0.2.3 idea,
    justified now only because it targets a subgroup with DIAGNOSED bias.

================================================== STAGE 2. VARIANCE REDUCTION (exempt from threshold; the guaranteed points)

The champion's tree side is a single retrain draw. Make the submission the AVERAGE of
independent draws:

2.1 SEED-BAG THE TREE PIPELINE: retrain the complete tree side (CDF-13 stack folds +
    2x LightGBM + XGBoost) N=5 times with different master seeds (fold splits AND model
    seeds). Average the 5 test-prediction vectors. Verify on the compass that the bag is
    not worse than a single draw (it should be equal or better); report the between-seed
    std of test predictions as the measured variance you just removed.
2.2 NN side is already a 10-seed average — keep as is.
2.3 If runtime is tight, N=3 is acceptable; document the choice.

From the LB-noise finding, this stage alone is worth roughly the 30-50 points that
separate a median draw from an unlucky one — it protects the score even if nothing else
lands.

================================================== STAGE 3. ENSEMBLE OF CHAMPIONS (use everything the project already built)

The project owns several full pipelines whose LB scores are within noise of each other but
whose configurations differ: 0.2.7 (rank-SBP features), 0.2.8 (H2, the champion), 0.2.9's
tree variant (H2 + its accepted internals), plus the Stage 2 seed-bag and, if kept, the
Stage 1 expert-corrected variant.

3.1 Regenerate (or load, where artifacts exist) June-holdout and test predictions for each
    variant, all retrained with the same protocol.
3.2 Compute the pairwise correlation matrix of holdout residuals — include only variants
    with correlation < 0.995 to at least one other member (near-duplicates add nothing).
3.3 Convex-weight ensemble: optimize weights on OOF/holdout WMAE with Nelder-Mead, then
    SHRINK halfway toward equal weights (the compass has 9 points; unshrunk weights would
    overfit it). Evaluate the shrunk ensemble once on the compass.
3.4 Accept by the standard threshold. If the optimized ensemble fails the threshold, also
    test the trivial equal-weight average of the top-3 variants — simple averages are the
    historically robust choice under weak validation.

================================================== STAGE 4. FINAL ASSEMBLY AND SAFETY CHECK

1. The submission = best accepted configuration; if nothing passed, submission = the
   Stage 2 seed-bagged champion (NOT the single-draw champion — the bag is the new safest
   baseline).
2. Sanity battery before writing the file: prediction distribution vs 0.2.8 submission
   (quantile-quantile table), share of predictions at the clip bounds, per-test-month mean
   prediction trajectory (should be smooth), no NaN, id order matches sample_submission.
3. Write submission.csv (';', decimal ','), clip [20000, 1500000].

================================================== REPORT (final markdown cell, Russian ok)

1. Reliability diagnostic verdict: was the 300k+ undocumented bias real or regression to
   the mean? (This answer alone is worth the iteration — it settles the last open
   substantive question.)
2. Fate of the expert/uplift if attempted, with numbers.
3. Measured between-seed variance and what the seed-bag changed on the compass.
4. Ensemble composition, correlation matrix summary, chosen weights (before/after
   shrinkage), compass score.
5. Final expected position vs 74220.95 with an honest confidence statement given the
   ~45-point LB noise floor.

HARD RULES: champion 0.2.8 untouched as reference; no Optuna, no pseudo-labeling, no new
ratio features; fold-safe everything; every Keep/Discard justified against the threshold;
variance-reduction measures exempt from the threshold but still verified non-negative on
the compass.
```
