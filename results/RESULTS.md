# Test results

Thresholds for overload detection were chosen on validation; each test set was scored once. GNN rows: mean ± sd over seeds. MAE in percentage points of loading; lower is better. F2 for overload detection (loading > 100%); higher is better.

## Validation (unseen outages)

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.141 | 0.419 | 0.884 | 0.900 | 0.823 |
| dc_change | 0.193 | 0.668 | 0.823 | 0.796 | 0.956 |
| no_change | 0.749 | 5.057 | 0.522 | 0.562 | 0.407 |
| dc_power_flow | 3.106 | 5.764 | 0.529 | 0.925 | 0.195 |
| phys_hetero_gatv2_L4_h192 | 0.152 ± 0.003 | 0.689 ± 0.083 | 0.877 ± 0.010 | 0.895 ± 0.013 | 0.813 ± 0.007 |

## A: seen outages, new loads

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.032 | 0.056 | 0.929 | 0.922 | 0.954 |
| dc_change | 0.212 | 0.955 | 0.842 | 0.817 | 0.960 |
| no_change | 0.850 | 4.072 | 0.588 | 0.592 | 0.575 |
| dc_power_flow | 3.186 | 5.845 | 0.618 | 0.937 | 0.262 |
| phys_hetero_gatv2_L4_h192 | 0.039 ± 0.001 | 0.083 ± 0.003 | 0.931 ± 0.002 | 0.925 ± 0.002 | 0.954 ± 0.003 |

## B: unseen outages (primary)

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.183 | 0.602 | 0.896 | 0.906 | 0.856 |
| dc_change | 0.186 | 0.424 | 0.920 | 0.906 | 0.982 |
| no_change | 0.793 | 3.777 | 0.562 | 0.569 | 0.537 |
| dc_power_flow | 3.153 | 5.218 | 0.634 | 0.980 | 0.262 |
| phys_hetero_gatv2_L4_h192 | 0.144 ± 0.007 | 0.663 ± 0.049 | 0.920 ± 0.001 | 0.935 ± 0.002 | 0.866 ± 0.010 |

## C: double outages

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.242 | 0.973 | 0.915 | 0.929 | 0.861 |
| dc_change | 0.407 | 1.733 | 0.859 | 0.838 | 0.955 |
| no_change | 1.620 | 8.044 | 0.460 | 0.438 | 0.580 |
| dc_power_flow | 3.269 | 6.461 | 0.676 | 0.928 | 0.324 |
| phys_hetero_gatv2_L4_h192 | 0.142 ± 0.002 | 0.525 ± 0.035 | 0.932 ± 0.002 | 0.926 ± 0.002 | 0.957 ± 0.004 |

## Comparisons (paired cluster bootstrap, 95% intervals)

Negative MAE difference and positive F2 difference favour the first model.

- **phys_hetero_gatv2_L4_h192 minus xgb_graph_features_physics, A: seen outages, new loads** (124 clusters), per seed: MAE +0.007 [+0.006, +0.009], F2 +0.000 [-0.020, +0.024]; MAE +0.007 [+0.005, +0.009], F2 +0.003 [-0.020, +0.027]; MAE +0.008 [+0.006, +0.010], F2 +0.004 [-0.019, +0.028]. Lower MAE on every seed: False; higher F2 on every seed: False.
- **phys_hetero_gatv2_L4_h192 minus xgb_graph_features_physics, B: unseen outages (primary)** (26 clusters), per seed: MAE -0.047 [-0.126, -0.001], F2 +0.025 [-0.002, +0.057]; MAE -0.034 [-0.091, -0.001], F2 +0.024 [-0.003, +0.058]; MAE -0.037 [-0.104, +0.003], F2 +0.025 [-0.001, +0.055]. Lower MAE on every seed: False; higher F2 on every seed: False.
- **phys_hetero_gatv2_L4_h192 minus xgb_graph_features_physics, C: double outages** (1688 clusters), per seed: MAE -0.102 [-0.115, -0.089], F2 +0.016 [+0.007, +0.025]; MAE -0.100 [-0.113, -0.088], F2 +0.017 [+0.007, +0.026]; MAE -0.098 [-0.111, -0.086], F2 +0.020 [+0.011, +0.029]. Lower MAE on every seed: True; higher F2 on every seed: True.
- **phys_hetero_gatv2_L4_h192 minus dc_change, A: seen outages, new loads** (124 clusters), per seed: MAE -0.173 [-0.238, -0.117], F2 +0.087 [+0.040, +0.134]; MAE -0.173 [-0.238, -0.118], F2 +0.089 [+0.044, +0.135]; MAE -0.172 [-0.237, -0.117], F2 +0.090 [+0.044, +0.138]. Lower MAE on every seed: True; higher F2 on every seed: True.
- **phys_hetero_gatv2_L4_h192 minus dc_change, B: unseen outages (primary)** (26 clusters), per seed: MAE -0.050 [-0.078, -0.025], F2 +0.001 [-0.070, +0.056]; MAE -0.037 [-0.063, -0.013], F2 -0.001 [-0.071, +0.059]; MAE -0.040 [-0.067, -0.017], F2 -0.000 [-0.070, +0.057]. Lower MAE on every seed: True; higher F2 on every seed: False.
- **phys_hetero_gatv2_L4_h192 minus dc_change, C: double outages** (1688 clusters), per seed: MAE -0.266 [-0.293, -0.243], F2 +0.072 [+0.055, +0.088]; MAE -0.264 [-0.291, -0.241], F2 +0.072 [+0.057, +0.089]; MAE -0.263 [-0.289, -0.239], F2 +0.076 [+0.060, +0.093]. Lower MAE on every seed: True; higher F2 on every seed: True.
- **xgb_graph_features_physics minus dc_change, A: seen outages, new loads** (124 clusters): MAE -0.180 [-0.246, -0.124], F2 +0.086 [+0.042, +0.135].
- **xgb_graph_features_physics minus dc_change, B: unseen outages (primary)** (26 clusters): MAE -0.003 [-0.048, +0.069], F2 -0.025 [-0.097, +0.028].
- **xgb_graph_features_physics minus dc_change, C: double outages** (1688 clusters): MAE -0.165 [-0.188, -0.144], F2 +0.056 [+0.039, +0.072].
