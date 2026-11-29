# Test results_no_physics

Thresholds for overload detection were chosen on validation; each test set was scored once. GNN rows: mean ± sd over seeds. MAE in percentage points of loading; lower is better. F2 for overload detection (loading > 100%); higher is better.

## Validation (unseen outages)

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features | 0.535 | 2.713 | 0.674 | 0.680 | 0.650 |
| no_change | 0.749 | 5.057 | 0.522 | 0.562 | 0.407 |
| gine_l8_h128_v2 | 0.368 ± 0.000 | 2.351 ± 0.000 | 0.626 ± 0.000 | 0.783 ± 0.000 | 0.348 ± 0.000 |

## A: seen outages, new loads

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features | 0.330 | 0.385 | 0.873 | 0.894 | 0.798 |
| no_change | 0.850 | 4.072 | 0.588 | 0.592 | 0.575 |
| gine_l8_h128_v2 | 0.051 ± 0.000 | 0.089 ± 0.000 | 0.839 ± 0.000 | 1.000 ± 0.000 | 0.510 ± 0.000 |

## B: unseen outages (primary)

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features | 0.600 | 1.636 | 0.702 | 0.715 | 0.653 |
| no_change | 0.793 | 3.777 | 0.562 | 0.569 | 0.537 |
| gine_l8_h128_v2 | 0.480 ± 0.000 | 1.553 ± 0.000 | 0.744 ± 0.000 | 0.890 ± 0.000 | 0.449 ± 0.000 |

## C: double outages

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features | 1.223 | 3.488 | 0.785 | 0.856 | 0.590 |
| no_change | 1.620 | 8.044 | 0.460 | 0.438 | 0.580 |
| gine_l8_h128_v2 | 0.550 ± 0.000 | 2.048 ± 0.000 | 0.802 ± 0.000 | 0.900 ± 0.000 | 0.559 ± 0.000 |

## Comparisons (paired cluster bootstrap, 95% intervals)

Negative MAE difference and positive F2 difference favour the first model.

- **gine_l8_h128_v2 minus xgb_graph_features, A: seen outages, new loads** (124 clusters), per seed: MAE -0.278 [-0.343, -0.216], F2 -0.034 [-0.057, -0.010]. Lower MAE on every seed: True; higher F2 on every seed: False.
- **gine_l8_h128_v2 minus xgb_graph_features, B: unseen outages (primary)** (26 clusters), per seed: MAE -0.121 [-0.199, -0.045], F2 +0.042 [-0.024, +0.126]. Lower MAE on every seed: True; higher F2 on every seed: False.
- **gine_l8_h128_v2 minus xgb_graph_features, C: double outages** (1688 clusters), per seed: MAE -0.674 [-0.708, -0.640], F2 +0.016 [+0.002, +0.030]. Lower MAE on every seed: True; higher F2 on every seed: True.
