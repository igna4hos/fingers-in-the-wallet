# PROMPT — alpha-0.2.8: Fix the Validation Compass, then Data-First Hypothesis Sweep

Context for the operator (not part of the prompt): five iterations after 0.2.2 passed local
validation and ALL lost on the leaderboard. This is not bad luck — the local metric is
decoupled from the LB. Any further feature engineering is gambling until the validation
scheme itself is repaired. Luckily we own a unique asset: 6 submissions with KNOWN LB scores.
They are ground truth for selecting a validation scheme. The prompt below forces the model
to fix the compass first, and only then run the data hypotheses — each pre-screened against
champion residuals before any training.

```
Run my commands in a new folder alpha-0.2.8. The final deliverables are exactly two files
in that folder: one self-contained notebook alpha-0.2.8.ipynb (runs top to bottom) and one
submission.csv ready for the competition.

You are a Kaggle Grandmaster specializing in tabular ML, known for repairing broken
validation schemes and for data-first (not architecture-first) analysis.

You are given:
1. train.csv, test.csv (separator ';', decimal ','), feature_description.csv.
2. The champion pipeline (model-0.2.2): tree-blend (LightGBM x2 + XGBoost on the 13-threshold
   CDF stack) + NN diversifier (residual MLP, entity embeddings, 9-quantile head, 10 seeds,
   CDF features as inputs), gamma = 0.2. Its artifacts (OOF predictions, holdout predictions,
   test predictions per component) are reproducible from the existing code.
3. Six past submissions with known leaderboard scores — this is calibration gold:

   submission | local holdout WMAE | leaderboard WMAE
   0.2.2      | 32247 (June)       | 74316.57
   0.2.3      | ~same (post-proc)  | 74451.40
   0.2.4      | 32200              | 74555.16
   0.2.5      | ~champion          | 74463.12
   0.2.6      | (3-split scheme)   | 74436.48
   0.2.7      | (3-split scheme)   | 74356.93

   (Load the actual submission CSVs from the corresponding model folders if present;
   at minimum, regenerate their test predictions from the archived code/configs.)

HARD RULES for the whole task:
- The champion 0.2.2 stays frozen as the fallback. If nothing passes the decision gates,
  submission.csv = the champion submission, and the notebook says so honestly.
- No hypothesis goes to model training before passing its cheap statistical pre-screen.
- No Optuna, no pseudo-labeling.
- Every experiment gets a row in the tracking table:
  Experiment | Pre-screen result | Proxy-val WMAE | vs champion | Above noise? | Keep/Discard

================================================== PART 1. REPAIR THE VALIDATION COMPASS (do this before ANY feature work)

STAGE 1.1 — Diagnose the local-vs-LB gap.
The June holdout WMAE is ~32k while the LB is ~74k — more than 2x. Target scale is stable
across train months, so the gap must come from composition: the test population carries a
different mix of metric weight. Verify:
1. Predict the full test set with the champion and with the 13-threshold CDF stack
   (survival function per test client).
2. Estimate the test income distribution from the CDF stack (per-client expected income and
   P(y > t) for each threshold). Compare with the train/holdout target distribution:
   share of clients with expected income > 150k, > 300k, > 500k in test vs June.
3. Estimate each test client's metric weight w via the known exact V-shaped w(y) curve
   applied to the distribution: E[w] = integral of w(y) dP(y|x). Compare total weight mass
   per expected-income decile: test vs June.
4. Report a table "where the LB metric actually lives" (share of estimated metric mass per
   income segment, test vs local holdout). If they differ materially, this alone explains
   why locally-validated changes die on the LB.

STAGE 1.2 — Build candidate LB-proxy validation schemes.
Construct these candidates:
  V0: current June holdout (known bad — baseline for comparison).
  V1: mean of 3 time splits (the 0.2.6 scheme).
  V2: importance-weighted WMAE. Train the adversarial classifier train-vs-test (it exists,
      AUC 0.99), get per-row p(test|x) on the holdout, weight each holdout row's metric
      contribution by the clipped density ratio p/(1-p) (clip at the 95th percentile).
      This makes the local metric mimic the test covariate distribution.
  V3: composition-matched WMAE. Reweight holdout rows so that the weight mass per
      predicted-income segment matches the test composition estimated in Stage 1.1
      (post-stratification on ~6 segments).
  V4: V2 and V3 combined (density ratio within matched segments).

STAGE 1.3 — Select the scheme using the 6 known submissions.
For each candidate scheme, score all 6 past submissions' prediction sets on it and compute
the Spearman rank correlation with their true LB scores. Also compute the pairwise ordering
accuracy (out of 15 pairs, how many ordered correctly). Select the scheme with the best
rank correlation. Requirements:
- The winner must order at least 12/15 pairs correctly; report the table for all candidates.
- If NO scheme reaches 12/15, fall back to the best available, but lower all decision
  confidence: in Part 3 only accept changes that improve the proxy by > 3x noise (see 1.4).
Six points is few — do not over-interpret small correlation differences; prefer the simpler
scheme when within 1 pair of the best.

STAGE 1.4 — Establish the noise floor.
Retrain the champion tree-blend with 3 different seeds (NN predictions reused), score each
on the winning proxy scheme. noise = std of the three scores. The acceptance threshold for
every later experiment is: improvement > 2 * noise (or > 3 * noise if Stage 1.3 fell back).
Report the threshold explicitly.

From here on, "proxy-val" means the winning scheme, and every Keep/Discard uses the
threshold. This is the most important output of the whole iteration: even if no feature
below survives, a working compass makes every future iteration cheaper.

================================================== PART 2. DATA-FIRST HYPOTHESES (EDA before any training)

Pre-screen protocol used by every hypothesis: test the candidate signal DIRECTLY against
champion OOF residuals (r = y - champion_oof), not against the target. A feature can only
help if it explains what the champion still gets wrong. Pre-screen passes if the candidate
shows |Spearman correlation| > 0.03 with r (signed, for location signals) or if a proposed
segment shows mean residual bias > 2 standard errors. Failed pre-screen = no training run,
log one line and move on.

H1 — INCOME CONSISTENCY TRIANGLE. Three independent income measurements exist:
incomeValue (self-declared), dp_ils_avg_salary_1y / salary_6to12m_avg (official/payroll),
and observed money behavior (turn_cur_cr_avg_act_v2 inflows, avg_6m_all spending).
Hypotheses: (a) contradictions are informative — build ratios declared/official,
inflow/official, spending/declared, plus flags |log-ratio| > threshold; (b) the "gray
income" segment (official salary low or missing, but inflow/spending high) is where the
champion systematically underestimates. Pre-screen: mean signed residual in the gray
segment vs the rest.

H2 — SPENDING FLOOR AND LIMIT-IMPLIED INCOME. A client cannot systematically spend more
than they earn, and banks set credit limits from verified income. Build: income_floor =
rolling max of (monthly spending aggregates), limit_implied = hdb_bki_total_max_limit and
hdb_bki_total_cc_max_limit scaled by a factor fitted on train medians (fit factor per
limit type), then features: max(floor, salary), floor / prediction-relevant salaries,
limit_implied / declared. Pre-screen: correlation of each with residuals, especially in
the top-2 predicted deciles where the metric mass sits.

H3 — MISSINGNESS-BLOCK SEGMENTS. Features come in source blocks (ILS/pension, BKI/credit
bureau, telecom, app/vertica, transactions). Missingness is block-wise, not random: no ILS
block = no official employment; no BKI = no credit history. Build per-block missing-share
features and the ~5-8 most frequent block-pattern combinations as a categorical. Hypothesis:
the champion errs differently per pattern. Pre-screen: mean |residual| and signed residual
per pattern, chi-square style comparison.

H4 — HARMFUL FEATURE GROUPS (subtractive, the direction 0.2.6 validated). Take the top-15
features by adversarial SHAP (drift drivers). For each, prepare the within-month percentile
version. Also form semantic groups (telecom, apps/vertica, device, geo-stats) and prepare
group-drop configurations. No pre-screen needed (this is removal, not addition) — these go
straight to Part 3 but count as ONE batch each.

H5 — REDUNDANCY PRUNE. Cluster the current ~137 features by |Spearman| > 0.95 on train;
keep the member with the best drift stability (lowest adversarial SHAP) per cluster.
Straight to Part 3 as one configuration.

H6 — CITY x OCCUPATION INTERACTION. The NN sees organization/position via embeddings; the
trees never got a usable version. Build fold-safe target statistics for
(city_smart_name x dp_ewb_last_employment_position) and (position alone) with smoothing
(min 100 obs, else back off to position, else global), as in classic target encoding with
time-ordered OOF. Pre-screen: does the encoding correlate with residuals on OOF?

Deliver after Part 2: a hypothesis scoreboard — for each: pre-screen statistic, verdict,
and for passed ones the list of concrete candidate features (expect ~10-30 total).

================================================== PART 3. CONTROLLED EVALUATION

1. Add passed candidates to the champion TREE pipeline in small thematic batches (one
   hypothesis = one batch), fold-safe where stacked/encoded. After each batch: retrain
   trees (NN untouched), rebuild the gamma=0.2 blend, score on proxy-val.
2. Accept a batch only if improvement > threshold from Stage 1.4. If accepted, it stays in
   for subsequent batches (greedy forward). Order batches by pre-screen strength.
3. Run H4 (drift removals / percentile replacements) and H5 (redundancy prune) the same way.
4. After the greedy pass, run one backward check: remove each accepted batch once; drop it
   if removal does not hurt by more than the threshold (protects against accumulation of
   coincidences).
5. If total accepted improvement on proxy-val is positive, retrain the FULL pipeline
   (trees with final feature set + NN with its 10 seeds; add accepted numeric features to
   the NN inputs too) on all train months, produce test predictions, clip to
   [20000, 1500000].
6. If nothing survives: submission.csv = frozen champion. State it plainly.

================================================== PART 4. DELIVERABLES AND REPORT

One notebook alpha-0.2.8.ipynb containing, in order: compass repair (tables from Stages
1.1-1.4, including the 6-submission rank-correlation table and the chosen threshold),
hypothesis scoreboard, batch evaluation table, final decision, and the code that wrote
submission.csv. Apply the known OpenMP fix (import order, KMP flag, torch threads) so
everything runs in a single Jupyter process.

The report section at the end must answer three questions in plain text:
1. Which validation scheme now tracks the LB, and how well (pairs ordered correctly)?
2. Where does the test metric mass live compared to the local holdout (Stage 1.1 table)?
3. Which data hypotheses survived, which died, and at which gate (pre-screen vs proxy-val)?
```
