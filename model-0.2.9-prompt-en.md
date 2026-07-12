# PROMPT — alpha-0.2.9: Compass v2, Constraint Arithmetic, Stack Injection, Horizon-Aware Selection

```
Run my commands in a new folder alpha-0.2.9. The final deliverables are exactly two files
in that folder: one self-contained notebook alpha-0.2.9.ipynb (runs top to bottom, with the
known OpenMP fix: KMP_DUPLICATE_LIB_OK, lightgbm imported before torch, torch CPU threads
disabled) and one submission.csv.

You are a Kaggle Grandmaster specializing in tabular ML.

You are given:
1. train.csv, test.csv (separator ';', decimal ','), feature_description.csv.
2. The new champion (model-0.2.8, LB 74220.95): tree-blend (LightGBM x2 + XGBoost) on the
   fold-safe CDF-13 stack + 6 H2 features (income_floor, limit_implied and their log-ratios),
   NN diversifier (10 seeds, entity embeddings, 9-quantile head, H2 + CDF features as inputs),
   gamma = 0.2. Reuse its code verbatim as the frozen fallback.
3. The V2 validation compass from 0.2.8: importance-weighted WMAE, holdout row weights
   multiplied by the clipped density ratio p/(1-p) from the adversarial train-vs-test
   classifier. Calibration quality so far: Spearman 0.676, 10/15 pairs on 6 submissions.
4. SEVEN calibration points now (local V2 score where known, LB score always):
   0.2.2 LB 74316.57 | 0.2.3 LB 74451.40 | 0.2.4 LB 74555.16 | 0.2.5 LB 74463.12 |
   0.2.6 LB 74436.48 | 0.2.7 LB 74356.93 | 0.2.8 V2 61604.3, LB 74220.95.
5. Established lessons that MUST shape this iteration:
   L1: The only surviving hypothesis family (H2) carried EXTERNAL-CONSTRAINT information
       (spending floor, limit-implied income) — economics the raw columns do not restate.
   L2: Candidates that merely re-encode existing columns die at proxy-val because the
       CDF-13 stack already absorbs their signal, even when they pass residual pre-screening.
   L3: The June-vs-LB gap (~32k vs ~74k) is driven mainly by forecast degradation over the
       1-5 month horizon, not by population composition (top-decile weight share differs by
       only +1.4 pp).
   L4: In 0.2.8, H2 features were added ONLY to the final tree models, NOT to the inputs of
       the 13 survival classifiers of the stack.
   L5: gamma = 0.2 has been frozen since 0.2.1 and was never re-examined under a working
       compass; the same is true for the intra-tree-blend weights.

Tracking table for everything:
Experiment | Gate passed | Proxy-val | vs champion | Above threshold? | Keep/Discard

================================================== STAGE 0. BASELINE

Reproduce the 0.2.8 champion end to end. Save component artifacts (OOF Jan-May, June
holdout, test predictions; the fold-safe stack; the H2 features). Confirm the V2 score of
the champion (~61604) and the noise threshold machinery from 0.2.8.

================================================== STAGE 1. COMPASS v2 (recalibrate with 7 points, attack the horizon blind spot)

1. Candidates:
   V2   — current scheme, unchanged (reference).
   V2c  — V2 with the adversarial classifier's probabilities calibrated by isotonic
          regression before forming the density ratio, and the ratio clip tuned over
          {P90, P95, P99} — pick within-candidate by rank correlation.
   V5   — HORIZON-AWARE: split train Jan-Apr -> validate on June (a 2-month gap mimics the
          mean test horizon), with V2-style density-ratio weighting on the June rows.
          Score of a submission config = retrain its trees on Jan-Apr (NN reuse is allowed
          as in 0.2.8's history reconstruction; document it).
   V6   — 0.5 * normalized V2 + 0.5 * normalized V5 (normalize each by the champion's score).
2. Score all 7 historical submissions under each candidate. Selection metric: Spearman rank
   correlation with LB and pairs ordered correctly out of 21. Prefer the simpler scheme when
   within 1 pair of the best.
3. Re-measure the noise floor (3 tree-blend seed retrains) on the winning scheme; the
   acceptance threshold stays 3 x noise unless the winner orders >= 17/21 pairs, in which
   case 2 x noise is allowed.
4. If V5/V6 wins, all Part 3 evaluations below use it, which automatically prices in
   horizon robustness (L3) for every decision.

================================================== STAGE 2. HYPOTHESES (all built on lesson L1: bring OUTSIDE information, not re-encodings)

Two-tier pre-screen for every candidate feature (fixes the L2 failure mode):
  Tier 1 (as before): |Spearman| > 0.03 with champion OOF residuals, or segment bias
         > 2 SE. Cheap filter.
  Tier 2 (new): marginal gain when added to a SMALL LightGBM (500 trees) trained on
         [top-20 champion features + the 6 monotonized survival probabilities S(t)] to
         predict the OOF residual. The candidate passes only if it improves this
         mini-model's weighted MAE by > 0.1% — i.e., it must carry signal the stack
         does NOT already encode. This is the gate that would have killed H1/H3/H6
         before wasting full retrains.

H7 — PENSION ARITHMETIC (strongest candidate, pure external knowledge). Russian pension
contributions are a fixed fraction of OFFICIAL salary up to an annual cap. Reconstruct:
   implied_official_salary_1 = dp_ils_accpayment_avg_12m / 0.22 (and the _6m, _3m versions;
   fit the effective divisor on train instead of assuming 0.22 — regress accpayment on
   dp_ils_avg_salary_1y over rows where both exist, use the fitted slope).
   implied_official_salary_2 from dp_ils_ipkcurrentyear_currentyearpensfactor: pension
   points are proportional to capped official salary; fit the proportionality constant on
   train the same way.
Then the consistency features: log(implied_1 / declared), log(implied_1 / inflow),
implied vs salary_6to12m_avg gap, cap_flag (salary at or above the contribution cap —
these clients' official data understates true income; interact the flag with inflow).
Run both pre-screen tiers.

H8 — CONSTRAINT FAMILY EXPANSION (mine the H2 vein deeper):
   floors: category-level spending floor (supermarkets + cash withdrawals + transfers-out
   as separate floors), floor trend (3m floor / 6m floor), floor percentile within month;
   limits: per-product limit_implied (cc / pil / auto / ip max limits separately, active
   vs total), overdue-adjusted version (discount limit_implied where
   hdb_bki_total_max_overdue_sum > 0);
   payouts: dp_payoutincomedata_payout_{avg,max,sum}_{3,6}_month vs declared/official
   log-ratios (payout data is a third external income measurement).
Run both pre-screen tiers; expect only a minority to survive Tier 2.

H9 — STACK INJECTION (structural, from L4; no pre-screen — it reuses already-accepted
features). Rebuild the fold-safe CDF-13 stack with the 6 accepted H2 features (plus any
H7/H8 survivors) INCLUDED in the survival classifiers' inputs. The stack is the champion's
main carrier; in 0.2.8 it never saw the constraint features. Then retrain the final trees
on the new stack. Evaluate as one batch on the winning compass. This is the single most
promising experiment of the iteration.

H10 — DECAY-AWARE FEATURE SELECTION (from L3). For each of the ~137 base features compute
a decay score: train a 1-feature LightGBM on Jan-Feb, measure its weighted MAE on March
(near) vs June (far); decay = (far - near) / near. Also compute each feature's permutation
importance at the 2-month-gap split. Form a candidate drop-list: features with high decay
AND whose gap-2 permutation importance is <= 0; test dropping them as one batch (and a
half-list variant). Removal batches need no pre-screen.

================================================== STAGE 3. CONTROLLED EVALUATION

Greedy forward over batches ordered by expected value: H9 first (uses proven features),
then H7, H8, H10-drop, exactly as in 0.2.8: retrain trees + rebuild blend per batch, accept
only above the Stage 1 threshold, backward check at the end (remove each accepted batch;
drop if removal hurts less than the threshold).

================================================== STAGE 4. CHEAP RE-CHECKS UNDER THE WORKING COMPASS (from L5)

These were rejected in 0.2.4 under a broken compass; re-price them now, each is minutes:
1. gamma scan for the NN: grid 0.05 ... 0.40 step 0.05 on the winning compass.
2. Intra-tree-blend weights (LGBM-a / LGBM-b / XGB): Nelder-Mead on OOF, evaluated once
   on the compass.
3. Final prediction clip bounds: currently [20000, 1500000]; test raising the lower clip
   to the train target minimum observed per month and lowering the upper to P99.9 of train.
Accept each only above threshold; these are free points if the old rejections were
compass artifacts.

================================================== STAGE 5. FINAL RETRAIN AND SUBMISSION

Retrain everything kept on all train months (Jan-Jun), 10 NN seeds, chosen gamma and blend
weights, clip, write submission.csv matching sample_submission.csv exactly (';' separator,
decimal ',', id order from sample). If nothing survived Stages 2-4: submission.csv = the
0.2.8 champion, stated plainly.

================================================== REPORT (final markdown cell)

1. Which compass won on 7 points, pairs ordered out of 21, and the new noise threshold.
2. Tier-1 vs Tier-2 pre-screen scoreboard — explicitly show which candidates Tier 2 killed
   that Tier 1 passed (validates the new gate).
3. Fate of H9 (stack injection) with numbers — it is the headline experiment.
4. The decay-score distribution and what H10 dropped, if anything.
5. Re-priced gamma/blend/clip decisions.
6. Honest one-paragraph assessment: what moved, what died, what to try next.

HARD RULES: no Optuna, no pseudo-labeling, fold-safe everything that touches the target,
champion 0.2.8 is the untouchable fallback, every Keep/Discard justified by a number
against the threshold.
```
