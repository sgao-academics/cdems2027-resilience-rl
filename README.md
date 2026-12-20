# Supply-chain resilience under a hidden regime — reproduction package

Code and result files for the paper *Supply Chain Resilience under Non-Stationary
Demand: Reinforcement Learning as a Policy Laboratory*.

The environment is a two-state hidden Markov demand-and-lead-time process with
censored observations (unobserved lost sales). A Bayesian belief is tracked exactly;
the firm chooses an order-up-to target and the share of the order sent to a fast
supplier. A PPO agent is trained on this environment, and every plug-in benchmark
rule is tuned on a held-out validation set of seeds before the test paths are used.

## Layout

```
03_code/        simulation, PPO, benchmarks, tuning, analysis
05_results/exp/ result files behind every number in the paper
               final_main2.json   main results (12 seeds, baselines, ablation,
                                  revealed-regime oracle, shock, policy curves,
                                  parameter variants)
               tuning_grid.json   199 baseline configurations (validation + test)
               shock_paths_r3.json, fig2_data_r3.npz   plotting inputs
               sm_extras.json     validation-side metrics and initialisation diagnostics
               screening_*.json   validation / test means of the screening protocols
               belief_diag.json   belief quality by regime
               occupancy.json     belief occupancy and the target set along realised
                                  paths (Table S14)
               onpath_hump.json   the 5-unit hump rule applied seed by seed on the
                                  realised paths (Table S15)
               pf_lower_bound.json  clairvoyant (perfect-foresight) lower bound
                                  for the 60 test paths (S14)
05_results/ppo_main/           12 trained PPO policies (seeds 300-311)
05_results/ppo_reveal_r3/      4 PPO policies that observe the true regime
05_results/ppo_var_*/          4 PPO policies per parameter variant
05_results/scr_*/              screening checkpoints (P1-P5, Q1-Q3, R1-R5)
05_results/bc_init*/           behaviour-cloning initialisations
supplementary/                 Supplementary Material (Sections S1-S14, Tables S1-S15,
                               Figures S1-S2)
```

## Seeds

| role | seeds |
|---|---|
| test paths (60, T = 500) | 500-559 |
| validation paths (50) | 400-449 |
| baseline tuning | 400-449 (50 validation paths) |
| protocol screening | 100-102 (rounds P, Q) and 200-203 (round R) |
| reported PPO policies | 300-311 |
| revealed-regime oracle | 300-303 |
| behaviour-cloning data | 1000-1059 (60 episodes) |

## Quick start

```bash
pip install numpy torch scipy matplotlib

# 1. tune all 199 plug-in configurations on the validation seeds (~12 min, CPU)
python 03_code/tune_baselines.py

# 2. reproduce every number in Table 1, the data behind Figures 1-2 and
#    Tables S4, S6-S12 (~12 min for final_analysis2.py, ~4 min for sm_extras.py, CPU)
python 03_code/final_analysis2.py
python 03_code/sm_extras.py
python 03_code/_belief_diag.py
python 03_code/fig_data2.py
python 03_code/numbers_sheet.py

# 2b. Section S14: clairvoyant lower bound (~4 s), belief occupancy (~1 min) and
#     the per-seed hump on the realised paths (~1 min); CPU
python 03_code/_pf_lower_bound.py
python 03_code/_occupancy.py
python 03_code/_onpath_hump.py

# 3. optional: retrain the twelve policies (600k steps each, ~4 min per seed)
python 03_code/run_batch.py jobs_main.json 5
python 03_code/run_batch.py jobs_variants.json 5
```

`final_analysis2.py` reads the policies in `05_results/ppo_main/`,
`05_results/ppo_reveal_r3/`, `05_results/ppo_var_*/` and the baseline grid in
`05_results/exp/tuning_grid.json`, and writes `05_results/exp/final_main2.json`.
Everything runs on CPU.

## Training protocol

* Actor-critic: two hidden layers of 128 tanh units; observation is the normalised
  vector (on-hand, pipeline, belief, previous sales, 4-period moving average of
  sales, stockout flag, inventory position).
* Initialisation: behaviour cloning of the (S)-Belief rule (k = 1.5, fast share 0),
  followed by a +0.9 shift of the fast-share output bias (initial share ~ 0.45).
* PPO: 600k steps, Gaussian exploration noise log std -1.5, entropy coefficient
  0.01, learning rate 3e-4, reward shift 150, discount 0.99, GAE lambda 0.95.
* Protocol screening (13 candidates, 3-4 seeds each) is documented in Supplementary
  Material S4 (Table S5). The chosen protocol, R3, has the lowest mean cost on the
  validation paths and on the test paths, which rank the candidates identically; the
  twelve reported policies are new seeds (300-311) trained under R3.

## Metrics

Average cost per period (holding + 10 per lost unit + purchasing), fill rate,
share of stockout periods, 5% CVaR of 52-period cost, bullwhip ratio
Var(Q)/Var(D), mean on-hand stock and mean fast share, evaluated on 60 unseen
paths of 500 periods with common random numbers.
