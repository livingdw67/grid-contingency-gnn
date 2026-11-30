# Grid contingency screening with graph neural networks

When a transmission line or transformer trips, which other branches overload? Grid operators screen
thousands of these "what if" cases (N-1 contingency analysis). This project builds GNN screening models
on the IEEE 118-bus system and tests them where a graph model should earn its keep: **outages the model
never saw in training**, and double outages when it trained only on single ones.

It is the follow-up to [cmapss-predictive-maintenance](https://github.com/livingdw67/cmapss-predictive-maintenance),
where a GNN on a fixed sensor graph tied XGBoost. The hypothesis there was that a GNN pays off when the
graph changes. Here every outage changes the graph.

**Try it:** [grid-gnn.streamlit.app](https://grid-gnn.streamlit.app), the GNN Lab: change the graph approach and
architecture and see how each model does on outages it never trained on.

**Result:** with DC power flow as an input, the GNN cut XGBoost's error by 41% on double outages it
never trained on (significant on every seed) and by 21% on unseen single outages (borderline); XGBoost
was slightly better on outages it had already seen. See [Results](#results).

## The turn in the middle

The first comparison was GNN versus XGBoost, both learning post-contingency loading from the
pre-contingency state. The GNN won on validation (MAE 0.37 vs 0.50 percentage points). Then the
**DC-change baseline**, the linear approximation operators already use (AC base case plus the DC power
flow's predicted change), beat both: validation MAE 0.19. A model that loses to the operators' own quick
method would never be used.

So the primary comparison changed (logged in [DESIGN.md](DESIGN.md) before any test set was scored):
both models now get the DC-change estimate as an input and learn the **AC correction** on top of it
(reactive power and voltage effects DC ignores). Machine learning corrects the physics instead of
replacing it. The comparison without DC input stays as a secondary result.

## Data

- **Grid:** IEEE 118-bus test system with PGLib-OPF v23.07 thermal limits: 118 buses, 175 lines,
  9 transformers, 53 generators, 99 loads.
- **Scenarios:** 300 load scenarios (one global factor U(0.85, 1.15) times a lognormal factor per load).
  Each gets an AC optimal power flow dispatch, as an operator's economic dispatch would, so the
  pre-contingency state is within every limit.
- **Contingencies:** each of the 177 non-islanding line and transformer outages, solved by AC power flow
  (pandapower) with the dispatch held fixed. DC power flow on the same cases for the baselines.
  41,385 cases; 68 AC power flows that didn't converge are dropped from every model's evaluation.
- **Splits:** outages and scenarios are both split 70/15/15. Test set **B** (primary) has 26 outages
  that never appear in training or validation. Test **A** reuses training outages under new loads.
  Test **C** has random double outages (training has none).

## Models

| Model | What it sees |
|---|---|
| No change | Pre-contingency loading |
| DC power flow | DC loading after the outage |
| DC change | AC pre-contingency loading + (DC post - DC pre) |
| XGBoost | One row per branch per case: branch, outage and scenario features, plus NetworkX graph features (hop and reactance distance to the outage, shared bus, change in edge betweenness) and a hand-built **detour** feature: the outaged flow split across the three shortest reactance-weighted alternative paths |
| GNN | The grid as a graph with the outaged branches removed and their pre-contingency flow placed on their end buses |

GNN design space (all searched by Optuna):

- **Graph:** homogeneous (buses only) or **heterogeneous** (bus, generator and load nodes; lines,
  transformers and impedance branches as separate edge types, each with its own weights).
- **Layer:** GCN (susceptance-weighted), GraphSAGE (sees no edge features), GAT, GATv2, GINE, Graph
  Transformer.
- Depth 2-10, width 64-192, virtual node on/off, aggregation, dropout, learning rate, weight decay,
  batch size, Huber delta, and extra loss weight on near-limit branches.

Both models are tuned with two-objective Optuna searches (validation MAE and validation F2 for overload
detection). The final configuration of each is chosen by one rule fixed before the searches ran: the
highest validation F2 among trials within 5% of the best validation MAE.

## Evaluation

- MAE of post-contingency loading (percentage points) and F2 for overload detection (> 100%), each
  model's threshold chosen on validation. Test sets scored once.
- **Paired cluster bootstrap** (2,000 resamples) for model differences. The resampled unit is the
  outaged branch, because that is what test B generalises over: its 26 outages x 45 scenarios are not
  1,170 independent cases, and the interval says so.
- GNN results are mean ± sd over 3 seeds; "better" means every seed's interval excludes zero.

## Results

Test sets scored once with the final models (after a float16-storage fix in the evaluation; see
DESIGN.md). Full tables, including recall and precision: [results/RESULTS.md](results/RESULTS.md).
GNN = heterogeneous GATv2, 4 layers, width 192, chosen by the selection rule; mean of 3 seeds
(seed-to-seed spread is at most 0.007 MAE and 0.002 F2).

**Primary comparison (both models get the DC-change estimate and learn the AC correction):**

| Test set | GNN MAE | XGBoost MAE | DC change MAE | GNN F2 | XGBoost F2 | DC change F2 |
|---|---|---|---|---|---|---|
| B: unseen outages (26 outages, primary) | **0.144** | 0.183 | 0.186 | **0.920** | 0.896 | **0.920** |
| C: double outages (never in training) | **0.142** | 0.242 | 0.407 | **0.932** | 0.915 | 0.859 |
| A: seen outages, new loads | 0.039 | **0.032** | 0.212 | **0.931** | 0.929 | 0.842 |

MAE in percentage points of post-contingency loading (no change scores 0.79, 1.62 and 0.85).

What the intervals say (paired cluster bootstrap, 95%, each of the 3 GNN seeds separately):

- **Double outages: the GNN wins clearly.** It cuts XGBoost's error by 41% (MAE -0.10, interval about
  -0.11 to -0.09 on every seed) and has higher F2 on every seed (+0.016 to +0.020). Against DC change it
  cuts error by 65% and raises F2 by 0.07. This is the case the hypothesis was about: a topology the
  model never saw. XGBoost's hand-built features describe one outage at a time; the GNN just reads the
  changed graph.
- **Unseen single outages: the GNN has 21% lower error than XGBoost** (MAE -0.034 to -0.047), with the
  interval excluding zero on 2 of 3 seeds and touching it on the third (+0.003), so by the rule fixed in
  advance it is not a clean win. F2 is +0.025, not significant. With only 26 test outages, the interval
  is wide by design. The GNN is the only learned model that beats DC change here (MAE -0.04 on every
  seed); XGBoost and DC change are indistinguishable (MAE -0.003, interval -0.048 to +0.069).
- **Seen outages: XGBoost is slightly more accurate** (MAE 0.032 vs 0.039, significant), F2 tied. When
  the outage is one it trained on, the tree model with outage-specific features is very hard to beat.
- **A caveat:** on heavily loaded branches (above 80%) for unseen single outages, DC change has the
  lowest error (0.42 vs 0.66 GNN and 0.60 XGBoost), although both learned models still find more of the
  real overloads at the operating threshold. On double outages the GNN is best on those branches too
  (0.53 vs 0.97 and 1.73).

**Secondary comparison (no DC input):** an untuned GNN (GINE, 8 layers, one seed) against XGBoost tuned
with the same two-objective search. The GNN has lower error on every test set (unseen outages 0.48 vs
0.60; double outages 0.55 vs 1.22; seen outages 0.05 vs 0.33; every interval excludes zero), but F2 is
mixed (lower on seen outages, not significantly different on unseen, higher on double outages). Both are
far behind DC change, which is why physics input became the primary comparison.

**The takeaway:** a GNN that learns the AC correction on top of DC power flow generalises to changed
topology better than XGBoost with careful graph features, and the advantage grows as the topology moves
further from training (seen < unseen single < double outages). For outages already in the training set,
the simpler model is as good or better.

## GNN Lab (Streamlit app)

Live at [grid-gnn.streamlit.app](https://grid-gnn.streamlit.app). An app for learning what each GNN design choice does: pick the graph approach, the layer type, the DC
input, depth, width, attention heads, aggregation, virtual node and training settings, and see how the
model does on outages it never trained on, against XGBoost and DC power flow.

- **Build a model:** the controls, with Optuna's best and suggested ranges marked in violet on the
  sliders (as in the park-crowd-forecast Model Lab). Results, learning curves per fold, the seen-vs-unseen
  gap, and a paired bootstrap verdict against the lab default, XGBoost or DC change. A configuration
  nobody has trained yet can be trained from the page when PyTorch is available.
- **What matters:** a full factorial (graph approach x layer type x DC input, 24 cells): main effects and
  interactions, with intervals from resampling outages.
- **Look inside a case:** the 118-bus grid drawn as a network, branches coloured by loading change (AC
  truth, your model, DC estimate, or your model's error), overloads ringed.
- **Optuna study:** two-objective trials (MAE, F2), the Pareto front, accuracy against training time,
  parameter importance; any trial opens in Build a model.
- **How the data is split:** the main study's split and the lab's folds, and why plain k-fold would
  flatter every model.

The lab never touches the test sets. It runs 3-fold cross-validation grouped two ways (by outage and by
load scenario) on the 45 validation scenarios x 151 development outages (6,795 cases), with a fixed
epoch count and a fixed 100% overload threshold, so nothing is chosen on the scored cases. Every outage
is scored as unseen once. Lab models train on about 3,000 cases a fold, so their errors run higher than
the main study's; the lab is for comparing designs with each other. Everything in it is exploratory.

```bash
python scripts/lab_grid.py folds        # deal the folds (results/lab/folds.json, committed)
python scripts/lab_grid.py refs         # no change, DC change, XGBoost on the same folds
python scripts/lab_grid.py grid         # the 24-cell factorial (resumable)
python scripts/lab_optuna.py --trials 20
streamlit run app/streamlit_app.py      # needs torch only for "Train it now"
```
## Limitations

- One synthetic grid, steady state only (no dynamics, protection or remedial actions).
- Loads vary randomly around one base case; real operating states have daily and seasonal structure.
- Test B has 26 unseen outages, so its intervals are wide by construction.

## Reproduce

```bash
# data (Windows or Linux; pandapower)
pip install -r requirements-gen.txt && pip install -e .
python -m gridgnn.generate --scenarios 300 --workers 20          # ~2.5 min on 20 cores

# training environment (CUDA 12.8 PyTorch for RTX 50-series; see scripts/setup_wsl.sh)
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements-train.txt
python scripts/run_baselines.py --physics --trials 40 --name xgb_graph_features_physics
python scripts/tune_gnn.py --physics --trials 14 --epochs 20 --out results/optuna_gnn_physics.json
python scripts/train_chosen.py --study results/optuna_gnn_physics.json --seeds 0 1 2
python scripts/evaluate.py --gnn <chosen prefix> --baselines xgb_graph_features_physics dc_change \
    --others no_change dc_power_flow
pytest -q tests
```

## Credits

- IEEE 118-bus case: Richard D. Christie, University of Washington; PGLib-OPF v23.07 limits
  ([power-grid-lib/pglib-opf](https://github.com/power-grid-lib/pglib-opf)), CC BY 4.0. The case file is
  in `data/raw/`.
- [pandapower](https://www.pandapower.org/) for AC/DC power flow and optimal power flow;
  [PyTorch Geometric](https://pyg.org/) for the GNNs; XGBoost, NetworkX and Optuna.
