# PROMPT — alpha-0.2.10: Data Archaeology (understand the dataset's structure, not the model)

Operator context: after 0.2.9, the compass is good (V2, Spearman 0.729, 15/21) and the
"combine existing columns" vein is exhausted — three iterations of constraint features,
stack injection and decay pruning died at the gate. External data is banned by the rules,
so the remaining information must live in the STRUCTURE of the dataset itself: where the
target comes from, whether the same people appear twice, what the metric formula literally
is, and how columns are dated. None of this has ever been examined. That is what this
iteration does.

```
Run my commands in a new folder alpha-0.2.10. Final deliverables: exactly two files in that
folder — a self-contained alpha-0.2.10.ipynb (runs top to bottom; OpenMP fix: KMP flag,
lightgbm imported before torch, torch CPU threads off) and submission.csv.

You are a Kaggle Grandmaster known for winning tabular competitions through data forensics
rather than modeling: target provenance, row identity, metric reverse-engineering.

You are given:
1. train.csv, test.csv (';', decimal ','), feature_description.csv.
2. The frozen champion model-0.2.8 (LB 74220.95): tree-blend on the fold-safe CDF-13 stack
   + 6 H2 constraint features, NN diversifier (10 seeds), gamma 0.2. Its full code exists;
   it is the untouchable fallback and the base for any accepted change.
3. The V2 compass: importance-weighted WMAE via adversarial density ratio. Add the newest
   calibration point (0.2.9: LB 74248.55) for EIGHT points / 28 pairs; re-verify Spearman
   and pair accuracy, re-measure the noise floor (3 seed retrains), threshold = 3 x noise.
4. Closed directions (do not revisit): stack injection (H9), decay-based drops (H10),
   payout ratios, recency weighting, residual location correctors, pseudo-labeling, Optuna.
5. Open deferred item: intra-blend weights + gamma=0.15 showed a consistent sub-threshold
   signal (-46.7 combined) in 0.2.9 — re-price it at the very end with the 8-point compass.

MINDSET RULES for this iteration:
- Every part below is an INVESTIGATION with a written finding first, and only then an
  optional model change gated by the compass. A finding with zero model change is a valid
  and valuable outcome.
- Findings must be stated with numbers (shares, counts, precision), not impressions.
- No new "ratio of column A to column B" features. That vein is closed.

Tracking table as usual:
Investigation | Finding (number) | Model change tested | Proxy-val | Keep/Discard

================================================== PART A. TARGET PROVENANCE (headline investigation #1)

Question: where does the target physically come from? If for some clients the target is
copied or trivially derived from a column we HAVE, that segment is predictable almost
exactly, and no gradient boosting exploits exact equality well.

A1. Exact and near-match census. For every income-like column
    (incomeValue, dp_ils_avg_salary_1y, dp_ils_avg_salary_2y, dp_ils_avg_salary_3y,
    salary_6to12m_avg, dp_ils_paymentssum_avg_12m/_6m, dp_payoutincomedata_payout_avg_*,
    first_salary_income, and any other column whose description mentions salary/income),
    compute the share of train rows where:
    - target == column exactly,
    - |target - column| < 1 ruble,
    - |target/column - 1| < 0.5%,
    - same three checks against column*12, column/12, round(column, -3).
    Report the full census table sorted by match share. Do it per month as well —
    provenance rules sometimes change over time.
A2. Quantization spectrum. Histogram of target modulo 1000, 500, 100, 10. What fraction of
    targets are round? Does roundness correlate with any is_missing pattern (round target =
    declared source, non-round = computed source)? Cluster rows by "roundness signature"
    and compare champion residuals across clusters.
A3. If A1/A2 reveal a provenance segment (even 3-5% of rows with match share > 80%):
    build a fold-safe binary classifier P(target matches column X) on the base features,
    and test two uses against the compass:
    (a) as an extra feature for the final trees;
    (b) prediction override: where P > tuned threshold, predict the matched column value
        (threshold tuned on OOF, evaluated on the compass).
    Overrides are powerful and dangerous — gate strictly, check the per-segment WMAE.

================================================== PART B. ROW IDENTITY (headline investigation #2)

Question: train ids and test ids never overlap, but do the same PHYSICAL clients appear in
several months under different ids? Train is Jan-Jun (7k->16k rows/month, growing), test is
Jul-Nov. If a bank sampled overlapping client pools, the test contains clients whose true
income we literally know from train.

B1. Calibrate the matcher WITHIN train (ground truth available):
    fingerprint = stable columns that should not change month to month: age (allow +-0 / +1
    at birthday), gender, city_smart_name, adminarea, addrref, dp_ewb_last_organization,
    dp_ewb_last_employment_position, tz_msk_timedelta, plus slow BKI aggregates
    (hdb_bki_total_cnt, hdb_bki_total_max_limit, bki_total_auto_cnt, mob_cnt_days-shifted).
    Match rows across different train months by exact fingerprint on the categorical part +
    tolerance on the numeric part (use a hash-blocking + within-block nearest neighbor).
    Report: number of matched pairs, estimated precision (share of matches where slow
    features that were NOT in the fingerprint also agree), and target persistence among
    matches: distribution of |y_a - y_b| / y_a. If median persistence error < 10%, identity
    carries real signal.
B2. If B1 precision is high (>90%) and persistence is strong: match test rows to train rows
    with the same procedure. Report match rate per test month (expect decay with horizon).
B3. Model change candidates (gate each on the compass):
    (a) feature: matched_train_target + match_confidence + months_since_match (NaN for
        unmatched — trees handle it);
    (b) blend override: prediction = alpha * matched_target + (1-alpha) * champion for
        matched rows, alpha tuned on within-train matched pairs across a time gap
        (e.g., Jan-Feb matched to May-Jun), never on the June holdout directly.
    Report per-month test match rates in the final report even if the change is discarded —
    it quantifies population overlap, which matters for every future iteration.

================================================== PART C. METRIC ARCHAEOLOGY (cheap, one hour)

w is an exact V-function of y (R^2=1.000, min near 80k). Recover its closed form: fit
candidates w = |y - a| / a; w = |y - a| / y; w = (y/a + a/y - 2); w = |log(y/a)| * b;
piecewise-linear in log(y). Report the best form, its parameters, and max absolute
deviation. Implications to check briefly:
- If w ~ |y - a|, then metric contribution ~ |y - a| * |y - yhat|: organizers punish errors
  proportionally to how far the client is from a. Verify that the champion's weighted-median
  post-processing (0.2.3, converged to zero shift) is consistent with this form — one
  paragraph, no retraining.
- Exact w(y) also upgrades Part A/B override evaluation (compute metric deltas exactly).

================================================== PART D. COLUMN DATING AND AVAILABILITY AUDIT

Question: which columns are stale relative to dt, and which break in test months?

D1. Parse feature_description.csv and classify every column by its window/lag semantics
    (12m/6m/3m/1m aggregates, "current", event-days counters). Report a table: column
    family x window length.
D2. Per-month trajectory of missingness and of median value for every column, Jan through
    Nov (train+test). Flag columns with a structural break at the train/test boundary
    (missingness jump > 10 pp, or median jump > 3x the within-train month-to-month
    variation). These are drift carriers no within-month rank can fix if the SOURCE died.
D3. For flagged columns, test ONE batch on the compass: replace them with their is_missing
    indicator only (keep the indicator, null the value). This differs from 0.2.9's H10
    (which dropped by decay score): here the criterion is a documented structural break,
    not a decay statistic.

================================================== PART E. ERROR BUDGET MAP (understanding where to aim next)

Using champion OOF residuals and exact w(y): decompose total metric mass into a 2D grid of
segments — income band (5 bands) x data-completeness pattern (top-6 block-missingness
patterns from 0.2.8's H3). For each cell report: share of metric mass, mean |weighted
residual|, mean signed residual. Deliver a ranked list of the 5 worst cells with a one-line
hypothesis each for WHY the champion fails there (e.g., "no-ILS high-inflow entrepreneurs,
underestimated"). NO model changes in this part — it is the aiming map for the next
iteration and the defense presentation.

================================================== PART F. DEFERRED RE-PRICING

With the 8-point compass and fresh noise floor, re-test the single deferred candidate from
0.2.9: intra-blend weights [0.316, 0.474, 0.210] + gamma 0.15, as ONE combined change.
Accept only above the new threshold. Two lines of code, minutes of compute.

================================================== PART G. FINAL ASSEMBLY

Combine all accepted changes (possibly none), retrain on all train months, clip to
[20000, 1500000], write submission.csv (';', decimal ',', id order from
sample_submission.csv). If nothing passed: submission.csv = champion 0.2.8, stated plainly.

================================================== REPORT (final markdown cell, in Russian is fine)

1. Provenance census table and the verdict: is any part of the target copied from columns?
2. Identity: within-train match precision, target persistence, test match rate per month.
3. The closed form of w(y) with parameters.
4. Columns with structural breaks at the train/test boundary and what was done.
5. The error budget map (5 worst cells with hypotheses) — the aiming list for 0.2.11.
6. Compass status on 8 points and the fate of the deferred blend/gamma candidate.
7. One honest paragraph: which single investigation should get the next iteration's budget.
```
