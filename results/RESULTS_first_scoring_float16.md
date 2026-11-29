# Test results

Thresholds for overload detection were chosen on validation; each test set was scored once. GNN rows: mean ± sd over seeds. MAE in percentage points of loading; lower is better. F2 for overload detection (loading > 100%); higher is better.

## Validation (unseen outages)

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.143 | 0.423 | 0.845 | 0.819 | 0.971 |
| dc_change | 0.196 | 0.673 | 0.725 | 0.910 | 0.399 |
| no_change | 0.751 | 5.062 | 0.503 | 0.620 | 0.286 |
| dc_power_flow | 3.106 | 5.764 | 0.529 | 0.925 | 0.195 |
| phys_hetero_gatv2_L4_h192 | 0.153 ± 0.003 | 0.691 ± 0.082 | 0.858 ± 0.008 | 0.864 ± 0.015 | 0.838 ± 0.020 |

## A: seen outages, new loads

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.034 | 0.062 | 0.882 | 0.857 | 0.998 |
| dc_change | 0.215 | 0.959 | 0.788 | 0.914 | 0.508 |
| no_change | 0.852 | 4.075 | 0.580 | 0.663 | 0.387 |
| dc_power_flow | 3.186 | 5.845 | 0.618 | 0.937 | 0.261 |
| phys_hetero_gatv2_L4_h192 | 0.041 ± 0.000 | 0.086 ± 0.003 | 0.925 ± 0.002 | 0.915 ± 0.002 | 0.965 ± 0.005 |

## B: unseen outages (primary)

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.185 | 0.606 | 0.839 | 0.824 | 0.906 |
| dc_change | 0.188 | 0.429 | 0.814 | 0.963 | 0.503 |
| no_change | 0.795 | 3.781 | 0.571 | 0.655 | 0.376 |
| dc_power_flow | 3.153 | 5.218 | 0.633 | 0.980 | 0.262 |
| phys_hetero_gatv2_L4_h192 | 0.145 ± 0.007 | 0.666 ± 0.048 | 0.922 ± 0.002 | 0.931 ± 0.003 | 0.885 ± 0.014 |

## C: double outages

| Model | MAE (pp) | MAE, branches >80% | F2 | Recall | Precision |
|---|---|---|---|---|---|
| xgb_graph_features_physics | 0.243 | 0.976 | 0.917 | 0.919 | 0.910 |
| dc_change | 0.408 | 1.735 | 0.803 | 0.881 | 0.594 |
| no_change | 1.621 | 8.045 | 0.487 | 0.512 | 0.409 |
| dc_power_flow | 3.269 | 6.461 | 0.676 | 0.928 | 0.323 |
| phys_hetero_gatv2_L4_h192 | 0.143 ± 0.002 | 0.527 ± 0.035 | 0.929 ± 0.002 | 0.919 ± 0.003 | 0.971 ± 0.004 |

## Comparisons (paired cluster bootstrap, 95% intervals)

Negative MAE difference and positive F2 difference favour the first model.

- **phys_hetero_gatv2_L4_h192 minus xgb_graph_features_physics, A: seen outages, new loads** (124 clusters), per seed: MAE +0.006 [+0.005, +0.008], F2 +0.040 [+0.008, +0.080]; MAE +0.006 [+0.005, +0.008], F2 +0.043 [+0.011, +0.081]; MAE +0.007 [+0.006, +0.009], F2 +0.044 [+0.012, +0.082]. Lower MAE on every seed: False; higher F2 on every seed: True.
- **phys_hetero_gatv2_L4_h192 minus xgb_graph_features_physics, B: unseen outages (primary)** (26 clusters), per seed: MAE -0.047 [-0.127, -0.002], F2 +0.081 [+0.013, +0.175]; MAE -0.035 [-0.091, -0.001], F2 +0.082 [+0.013, +0.181]; MAE -0.037 [-0.104, +0.002], F2 +0.085 [+0.017, +0.182]. Lower MAE on every seed: False; higher F2 on every seed: True.
- **phys_hetero_gatv2_L4_h192 minus xgb_graph_features_physics, C: double outages** (1688 clusters), per seed: MAE -0.102 [-0.116, -0.089], F2 +0.009 [-0.000, +0.019]; MAE -0.100 [-0.113, -0.088], F2 +0.013 [+0.003, +0.023]; MAE -0.098 [-0.112, -0.086], F2 +0.013 [+0.003, +0.022]. Lower MAE on every seed: True; higher F2 on every seed: False.
- **phys_hetero_gatv2_L4_h192 minus dc_change, A: seen outages, new loads** (124 clusters), per seed: MAE -0.174 [-0.239, -0.118], F2 +0.135 [+0.104, +0.167]; MAE -0.174 [-0.239, -0.118], F2 +0.137 [+0.106, +0.168]; MAE -0.173 [-0.238, -0.118], F2 +0.138 [+0.107, +0.169]. Lower MAE on every seed: True; higher F2 on every seed: True.
- **phys_hetero_gatv2_L4_h192 minus dc_change, B: unseen outages (primary)** (26 clusters), per seed: MAE -0.051 [-0.079, -0.026], F2 +0.106 [+0.079, +0.138]; MAE -0.038 [-0.064, -0.014], F2 +0.106 [+0.077, +0.147]; MAE -0.041 [-0.068, -0.018], F2 +0.109 [+0.082, +0.147]. Lower MAE on every seed: True; higher F2 on every seed: True.
- **phys_hetero_gatv2_L4_h192 minus dc_change, C: double outages** (1688 clusters), per seed: MAE -0.267 [-0.294, -0.243], F2 +0.123 [+0.108, +0.138]; MAE -0.265 [-0.292, -0.241], F2 +0.127 [+0.113, +0.141]; MAE -0.263 [-0.290, -0.240], F2 +0.127 [+0.112, +0.142]. Lower MAE on every seed: True; higher F2 on every seed: True.
- **xgb_graph_features_physics minus dc_change, A: seen outages, new loads** (124 clusters): MAE -0.180 [-0.246, -0.124], F2 +0.094 [+0.045, +0.137].
- **xgb_graph_features_physics minus dc_change, B: unseen outages (primary)** (26 clusters): MAE -0.003 [-0.048, +0.069], F2 +0.025 [-0.069, +0.106].
- **xgb_graph_features_physics minus dc_change, C: double outages** (1688 clusters): MAE -0.165 [-0.189, -0.145], F2 +0.114 [+0.099, +0.128].
