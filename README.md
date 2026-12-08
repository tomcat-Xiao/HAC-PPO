# HAC-PPO: Safety-Shielded Local Trajectory Correction for Weather-Modification UAVs

Reproducible simulation benchmark and reference implementation for the paper
*"A Reproducible Safety-Shielded Benchmark for Local Trajectory Correction of
Weather-Modification UAVs: A Paired Evaluation with Explicit Negative Results."*

Code, configurations, per-episode raw results, LaTeX tables, figures and the
final policy checkpoints are released together so that every reported number can
be regenerated without private data.

## What is included

- 3-D procedural atmosphere: liquid-water-content clouds, supercooled icing,
  wind power law + shear layer, travelling gusts, Ornstein-Uhlenbeck turbulence,
  EDR, temperature inversions/heat plumes and terrain.
- Reduced-order 3-DOF fixed/composite-wing UAV with turn-rate and climb limits,
  energy model, icing/heat degradation, and action/sensor delays.
- Partially observable forward radar/lidar with noise, dropout and delay;
  policies never observe the global atmospheric fields.
- HAC-PPO: constrained PPO with a cost critic and adaptive Lagrangian, one-step
  safety projection, smoothness loss, command-rate limiter and a lightweight CNN
  weather encoder with a GRU forecast branch.
- Baselines: APF, DWA/VO, A*, RRT*, sampling MPC, vanilla PPO, PPO with the same
  shield, and PPO with the same shield plus forecast input.
- Metrics: success, safe success, intrusion, clearance, path length, energy,
  arrival time, jerk/curvature, correction count and window retention.
- Edge experiments: parameter count, MACs, single-thread CPU latency, INT8
  dynamic quantisation, 5/10/20 Hz control and 50-200 ms injected delay.

## Repository layout

```
uav_rl/
  atmosphere.py      3-D fields and hazard severity
  scenarios.py       procedural scenario sampler
  uav.py             3-DOF dynamics, energy, icing/heat derating
  sensor.py          forward sensor with noise/dropout/delay
  env.py             partially observable MDP and metrics
  evaluation.py      unified evaluation of policies and baselines
  metrics.py         mean +/- std, paired tests, LaTeX helpers
  plotting.py        300 dpi figures
  algorithms/        HAC-PPO, networks, shield, predictor, vector env
  baselines/         APF, DWA, A*, RRT*, sampling MPC
scripts/             train / evaluate / figures / report pipeline
configs/default.yaml all physical, sensor, reward, RL and scenario parameters
run_all.py           one-command pipeline (quick / standard / full)
outputs/raw/         per-episode CSV/JSON, training logs, summary.json
outputs/tables/      generated LaTeX tables
outputs/figures/     generated PDF/PNG figures (300 dpi)
outputs/checkpoints/ final policy checkpoints, configs and training logs
manuscript*/         LaTeX sources, PDFs and DOCX versions of the paper
demo/                self-contained interactive visualisation (interactive_v2/index.html)
results_report.md    paper-ready numerical report
```

## Environment

Reference environment: Windows, Python 3.10.9, PyTorch 1.12.1 (CPU), NumPy,
SciPy, pandas, matplotlib and PyYAML. No CUDA GPU is required; the nominal policy
has about 0.17 M parameters.

```bash
python -m pip install -r requirements.txt
```

## One-command reproduction

```bash
# Fast smoke test (minutes)
python run_all.py --profile quick --workers 4

# Paper-scale run: main methods x 10 seeds, ablations x 5 seeds, 80k steps
python run_all.py --profile standard --workers 6

# Long run (200k steps per variant)
python run_all.py --profile full --workers 6
```

`run_all.py` runs training, all evaluation suites, figure/table generation and
`results_report.md`. Stages can be resumed independently:

```bash
python scripts/train_all.py --timesteps 80000 --workers 6
python scripts/evaluate_all.py --workers 6
python scripts/make_figures_tables.py
python scripts/make_report.py
```

## Paper tables, figures and scripts

All numbers in the paper are produced by `scripts/make_figures_tables.py` from
the per-episode files in `outputs/raw/`.

| Paper item | Generated artefact | Producing function | Raw input |
| --- | --- | --- | --- |
| Scenario parameters | `outputs/tables/table_scenario.tex` | `make_static_tables` | `configs/default.yaml` |
| Metric definitions | `outputs/tables/table_metrics.tex` | `make_static_tables` | static definitions |
| Hyperparameters | `outputs/tables/table_hyperparameters.tex` | `make_static_tables` | `configs/default.yaml` |
| Main comparison | `table_main.tex` / `fig_main_comparison`, `fig_pareto` | `make_main`, `plot_main_comparison`, `plot_pareto` | `main_eval.csv` |
| Ablation | `table_ablation.tex` / `fig_ablation` | `make_ablation`, `plot_ablation` | `ablation_eval.csv` |
| Cross-scenario generalisation | `table_generalization.tex` / `fig_generalization` | `make_generalization`, `plot_generalization` | `generalization_eval.csv` |
| Robustness | `table_robustness.tex` / `fig_robustness` | `make_robustness`, `plot_robustness` | `robustness_eval.csv` |
| Real-time stress | `table_realtime.tex` / `fig_realtime` | `make_realtime`, `plot_realtime` | `realtime_eval.csv` |
| Onboard latency / edge | `table_latency.tex` / `fig_latency` | `make_latency`, `plot_latency` | `edge_latency.csv`, `edge_closed_loop_*.csv` |
| Training curves | `fig_training_convergence` | `plot_training_curves` | `training_eval_all.csv` |
| Scenario / trajectory illustration | `fig_scenario_trajectories` | `plot_scenario_and_trajectory` | `representative_trajectories.npz` |

The typeset copies in `manuscript/tables`, `manuscript_jirs` and
`manuscript_zh/tables` contain the same numeric entries as `outputs/tables`;
they differ only in layout, captions and footnotes.

## Seeds and data splits

- **Main comparison:** 10 training/evaluation seeds
  `101, 202, 303, 404, 505, 606, 707, 808, 909, 1010`, 10 episodes per seed
  (100 paired scenarios per method).
- **Ablations:** 5 seeds `101, 202, 303, 404, 505`, 10 episodes each.
- **Generalisation:** the same 5 policy seeds, 8 episodes per OOD split
  (`ood_lwc`, `ood_wind`, `ood_combo`).
- **Robustness:** 4 episodes per perturbation level; **real-time:** 1 episode per
  control rate and seed.
- Scenario seeds are `seed * 100000 + episode * 7919 + offset`, with offsets
  `0` (test in-distribution), `555` (validation), `111/222/333` (OOD),
  `444` (robustness) and `777` (real-time). Validation and test streams therefore
  never share a scenario seed. Domain randomisation is applied only to the
  training split.

## Checkpoints and retraining

Final checkpoints are included under `outputs/checkpoints/` (`model_*_seed*.pt`,
each < 1 MB, about 53 MB in total, plus their configs, summaries and training
logs). Development folders (`_smoke*`, `res_*`) and historical snapshots
(`outputs/v1`, `v2`, `v3_pre_revision`) are intentionally not committed.

Reference training cost: one HAC-PPO run of 79,872 environment steps took
786.6 s wall time on the 24-core CPU host with `TORCH_THREADS=2` (see
`outputs/checkpoints/summary_hac_ppo_seed101.json`). The paper-scale profile
trains 80 runs (4 main methods x 10 seeds and 8 ablations x 5 seeds).

To retrain from scratch:

```bash
python scripts/train_all.py --methods hac_ppo ppo ppo_shield ppo_shield_pred \
  --seeds 101 202 303 404 505 606 707 808 909 1010 --timesteps 80000 --workers 6

python scripts/train_all.py --methods no_shield no_smooth no_weather no_lagrangian \
  small no_cvar no_predictor no_dr \
  --seeds 101 202 303 404 505 --timesteps 80000 --workers 6
```

Then run `python run_all.py --skip-train --workers 6` to regenerate evaluation,
tables, figures and the report.

## Demo

Open `demo/interactive_v2/index.html` in a browser for a self-contained
three.js visualisation of paired HAC-PPO/PPO episodes. No server or external
asset is required.

## Honesty notes

- **No real flight or wind-tunnel data.** The atmosphere and UAV are
  reduced-order models; all numbers are simulation results.
- **No Jetson-class hardware.** Latency is measured on a host CPU with a single
  thread; the "3x edge" column is an explicit scaling estimate.
- The safety projection constrains *sensed* risk only. It provides empirical risk
  reduction, not a hard safety guarantee.
- Five seeds are used for most ablation metrics; paired Wilcoxon tests with five
  pairs have limited power. Per-episode raw data and effect sizes are released
  together with the p-values.
- References are limited to verifiable records; no DOI is invented.
