# Design (fixed before any model was trained)

Written 2026-11-28, before the first model run. Changes after results are listed at the end with dates.

## Question

When a line or transformer trips, which other branches overload? Grid operators screen thousands of these
"what if" cases (N-1 contingency analysis). A full AC power flow per case is exact but slow at scale; the
quick approximation in practice is DC power flow. Can a graph neural network screen contingencies well,
and does it beat a strong XGBoost model when the outage is one it never saw in training?

The follow-up to `cmapss-predictive-maintenance`, where a GNN on a fixed sensor graph tied XGBoost. The
hypothesis there was that a GNN earns its complexity when the graph changes. Every outage changes this graph.

## Data

- Grid: IEEE 118-bus system with PGLib-OPF v23.07 thermal limits (`pglib_opf_case118_ieee.m`, CC BY 4.0).
  118 buses, 175 lines, 9 transformers, 2 impedance branches, 53 generators, 99 loads.
- Load scenarios: every load gets the same global factor U(0.85, 1.15) times its own lognormal factor
  (sigma 0.08), applied to P and Q.
- Dispatch: AC optimal power flow (pandapower, PGLib costs) per scenario, as an operator's economic
  dispatch would. The pre-contingency state is within all limits; outages create the overloads.
- Contingencies: each outage removes one line or transformer (N-1), or two (N-2), with generator setpoints
  held at the dispatch and the slack bus absorbing the change. AC power flow gives the truth. Outages that
  split the grid into islands are excluded. Cases whose AC power flow does not converge are dropped from
  every model's evaluation alike, and counted.
- Impedance branches stay in the graph but are never outaged or scored (no rating).

## Splits

- Outages (non-islanding branches) are split at random (seed 0): 70% train, 15% validation, 15% test.
  Test outages never appear in training or validation.
- Load scenarios are split 70 / 15 / 15 the same way.
- Training: train scenarios x train outages (N-1 only).
- Validation (model selection, thresholds, Optuna): validation scenarios x validation outages.
- Test, scored once at the end:
  - A, seen outages: test scenarios x train outages
  - B, unseen outages (primary): test scenarios x test outages
  - C, double outages: test scenarios x random non-islanding pairs (training has no N-2 at all)

## Inputs (the same information for every model)

Pre-contingency state from the dispatch: bus loads, generator outputs and voltage setpoints, bus voltages
and angles, branch flows (P, Q) and loading. Network parameters: branch r, x, b, rating, transformer flag.
The outage: which branches are out.

- GNN: the outaged branches are removed from the graph.
- XGBoost: one row per branch per contingency, with the branch's own features, the outaged branch's
  features, and graph features from NetworkX (hop distance and reactance-weighted distance to the outage,
  shared bus, change in edge betweenness after the outage). Plus a detour feature: the outaged flow is
  split across the three shortest reactance-weighted paths between its endpoints, in proportion to each
  path's conductance, and each branch gets the signed share it would carry. That is a hand-built cousin of
  the DC line-outage factor, so XGBoost starts with real physics intuition.
- DC power flow is a baseline on its own. Whether models may also see the DC estimate as an input is a
  separate ablation ("physics feature"); the primary comparison has no DC input.

## Targets and metrics

- Target: post-contingency loading (%) of every in-service branch (AC power flow). Learned models predict
  the change from pre-contingency loading.
- Primary metric: mean absolute error of loading (percentage points) on test set B, and overload detection
  (loading > 100%) by F2 on test set B, with each model's threshold chosen on validation.
- Secondary: the same on test sets A and C; recall at 95% precision; error on branches above 80% loading.
- Comparison: paired cluster bootstrap, 2,000 resamples, 95% interval for GNN minus XGBoost. "Better"
  means the interval excludes zero. The resampled unit is what the test generalizes over: on sets A and B,
  the outaged branch (all its load scenarios and branches move together; set B has only 26 outages, so its
  interval is honest about that); on set C, the outage pair.
- GNN results are the mean and spread over 3 seeds. Every model, including XGBoost, gets the same tuning
  budget on validation.

## Baselines

1. No change: post-contingency loading = pre-contingency loading.
2. DC power flow on the post-outage network.
3. XGBoost with graph features (above).

## Changes after results

All changes below were made after looking at validation results only. No test set had been scored.

- 2026-11-28, DC baseline. Raw DC power flow had a validation MAE of 3.1 percentage points (worse than
  "no change", 0.75), mostly because pandapower's DC loading ignores reactive power. Operators use DC
  as a change estimate on top of the AC base case, so a "DC change" baseline was added: AC pre-contingency
  loading + (DC post-contingency loading - DC pre-contingency loading). The raw DC baseline stays in the
  tables. The dataset was regenerated with DC pre-contingency loading added; every other array was
  bit-identical to the first build.
- 2026-11-28, GNN training. The first full GNN run trained unstably (validation MAE jumped between 0.48
  and 0.88). Fixes: the target (loading change) is standardised by its training standard deviation, the
  Huber delta is in those units, residual blocks are pre-norm, the virtual node is layer-normalised, and
  the default learning rate dropped from 1e-3 to 5e-4. The rerun converged (validation MAE 0.368).
- 2026-11-28, tuning objective. Tuning on MAE alone favoured models that are accurate on the 83% of
  branches that barely move but weaker at overload detection (validation F2 0.63). Both the GNN and
  XGBoost searches now have two objectives, validation MAE and validation F2, and both may weight
  near-limit rows (true post-contingency loading of 90% or more) by 1, 2, 4, 11 or 31 times. The final
  configuration of each model is chosen by one rule fixed before the searches ran: the highest
  validation F2 among trials whose validation MAE is within 5% of that search's best. XGBoost's final
  refit stops on validation, as the GNN keeps its best validation epoch. The first, MAE-only XGBoost
  search is kept as `xgb_graph_features_mae_only`.
- 2026-11-28, primary comparison. The DC-change baseline beat every learned model on validation
  (MAE 0.193, F2 0.823; GNN 0.368 / 0.626; XGBoost 0.499 / 0.572). A model that loses to the operators'
  own quick method would never be used, so the planned "physics feature" ablation becomes the primary
  comparison: both models get the DC-change estimate as an input (XGBoost: DC post-contingency loading,
  DC change, DC-change estimate; GNN: DC change on every branch) and predict the AC truth's residual from
  the DC-change estimate. The question becomes: which model learns the AC correction to DC better? The
  comparison without DC input stays as a secondary result. Both are scored on the test sets once.
- 2026-11-28, search budget. The laptop can't charge while running, so the GNN physics search is capped
  at 14 completed trials (Daniel's call; 8 had finished when it was paused). XGBoost's searches ran 40
  trials each, but they are cheap (seconds per trial versus about 10 minutes); the GNN's 14 trials took
  far more compute. The selection rule is unchanged.
- 2026-11-28, repeated trials. When the paused search resumed, Optuna's sampler was rebuilt with the same
  seed while the study still had fewer than its 10 random start-up trials, so trials 9 and 10 repeated
  the settings of trials 0 and 1 (and matched their scores to within 0.001). The 14 completed trials hold
  12 distinct configurations. The rule chose trial 13 (heterogeneous GATv2, 4 layers, width 192, 8 heads,
  no virtual node; validation MAE 0.147, F2 0.880), which is not affected by the repeats.
- 2026-11-29, prediction precision (after the first test scoring). The first scoring read predictions
  stored as float16, whose step near 100% loading is 0.0625 percentage points: as large as some of the
  differences measured, and coarse enough to move overload thresholds (XGBoost's validation F2 read 0.845
  from the float16 file and 0.884 in float32). Every run's predictions were recomputed in float32 from
  its saved model (`scripts/repredict.py`; the GNN re-predictions matched the stored ones to within
  float16 rounding) and the test sets were scored again. No model, setting or threshold rule changed.
  The first scoring is kept in `results/RESULTS_first_scoring_float16.md`. The correction was less
  favourable to the GNN: on test B its F2 lead over XGBoost shrank from +0.08 to +0.025 (no longer
  significant), and on test A a significant F2 lead became a tie. `results/RESULTS.md` is the result.
