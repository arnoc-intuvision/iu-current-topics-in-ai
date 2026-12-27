# SAC battery dispatch under sensor degradation

Code for a study of how the observation pre-processing stage affects a Soft Actor-Critic (SAC)
battery controller when its sensors fail. The environment uses 13 months of 15-minute metering data
from one anonymised commercial site in South Africa, with a simulated 2,000 kWh / 1,000 kW battery,
a time-of-use tariff and a monthly maximum-demand charge.

## Study arms

| Arm | What the SAC agent observes |
|---|---|
| B0 | Rule-based controller, used as the baseline |
| S0 | Trained on clean data |
| S1 | Trained on corrupted data, no reliability stage |
| S2 | Corrupted data + deterministic reliability rule |
| S3 | Corrupted data + learned reliability head (MLP) |

## Sensor faults

| Fault | Description | Used in training |
|---|---|---|
| F1 | Dropout (sentinel value) | yes |
| F2 | Meter stuck at zero | yes |
| F3 | Spikes and sentinels | yes |
| F4 | Slowly drifting irradiance bias | yes |
| F5 | Drift on the grid meters | held out |
| F6a / F6b | Time shift of all data channels / weather channels only | held out |

Each fault has severities 1-3. Faults change only the observation; reward and battery dynamics always
use the true data.

## Observation and action

The base observation has 22 channels: 8 sensor readings, 3 PV forecasts, the tariff, 4 battery and demand
states, and 6 time encodings. All arms also receive 7 dispatch features (6 future tariffs and the time of
day). S2 and S3 add 24 reliability flags: reliability, validity and staleness for each sensor.

The action is one value in [-1, 1], the fraction of rated battery power. Positive values discharge.

## Where to look

| Topic | File |
|---|---|
| Fault parameters | `src/sacbess/corruption/faults.py` |
| Fault injection | `src/sacbess/corruption/wrapper.py` |
| Environment, reward and charge guard | `src/sacbess/env/microgrid_env.py` |
| Rule-based controller (B0) | `src/sacbess/env/baselines.py` |
| Detection features | `src/sacbess/reliability/features.py` |
| S2 rule / S3 learned head | `src/sacbess/reliability/deterministic.py` / `learned_head.py` |
| Reliability-aware state encoding | `src/sacbess/reliability/wrapper.py` |
| Training one agent | `scripts/train_sac.py` |
| Training, evaluating and comparing the arms | `scripts/run_protocol.py` |

```
configs/              environment settings used by every run
data/processed/       cleaned dataset, splits, scaler
src/sacbess/          environment, faults, reliability stage, replay buffer
scripts/              main study: data preparation, training, evaluation
scripts/analysis/     further evaluations and benchmarks
scripts/experiments/  training runs outside the main study
runs/                 results
tests/                28 unit tests
```

### Analysis scripts

| Script in `scripts/analysis/` | Purpose |
|---|---|
| `probe_eval.py` | SAC compared with B0 and an idle battery on clean data |
| `oracle_bound.py` | Best possible savings with perfect foresight (linear program) |
| `reward_audit.py` | What the reward signal teaches the agent |
| `eval_seasonal.py`, `eval_seasonal_add.py` | Seasonal evaluation on eight, then nine weeks |
| `head_benchmark_channel_matched.py` | Fault detection accuracy within each channel |
| `head_benchmark.py` | Fault detection accuracy of the rule, MLP head and CNN head |
| `eval_arm.py`, `eval_ladder.py` | Evaluation of the fine-tuned models and their checkpoints |
| `mpc_comparator.py` | Model predictive control baseline, used by `eval_seasonal.py` |

### Experiment scripts

| Script in `scripts/experiments/` | Purpose |
|---|---|
| `train_s0_50k.sh`, `train_s0_250k.sh` | Effect of the training budget |
| `train_s0_entropy_sweep.sh` | Effect of a fixed entropy coefficient |
| `train_s0_demos.sh` | Effect of B0 demonstrations and tariff features |
| `train_s0_final_recipe.sh` | Final training recipe on clean data |
| `finetune_fresh_buffer.sh`, `finetune_kept_buffer.sh`, `finetune_checkpoints.sh` | Clean training followed by fine-tuning on corrupted data |
| `train_s3_cnn_head.sh` | S3 with a CNN reliability head |

### Stored results

| File in `runs/` | Content |
|---|---|
| `protocol/results.parquet` | Main study: every arm, seed and fault condition |
| `protocol/analysis_retained.csv` | Retained performance with bootstrap intervals |
| `protocol/analysis_companions.csv` | Cost, clipping and action deviation per condition |
| `protocol/results_seasonal9.parquet` | Seasonal evaluation on nine weeks |
| `protocol/reward_audit.csv`, `reward_audit_lp.csv` | Reward audit |
| `protocol/episodes_*.csv`, `train_*.log` | Training history per agent |
| `head_bench/*.csv` | Fault detection benchmarks |

## Reproducing the study

```bash
conda env create -f environment.yml && conda activate ctia_venv
pytest tests/

# Main study
python scripts/build_canonical.py
python scripts/train_head.py
python scripts/run_protocol.py train --steps 300000 --seeds 10 --workers 8
python scripts/run_protocol.py eval --seeds 10 --workers 4
python scripts/run_protocol.py analyze

# Further analyses
python scripts/analysis/probe_eval.py --dir runs/probe_1k --episodes 30   # SAC vs B0 on clean data
python scripts/analysis/oracle_bound.py                                   # perfect-foresight bound
python scripts/analysis/reward_audit.py                                   # reward signal checks
python scripts/analysis/eval_seasonal.py --workers 8                      # eight test weeks
python scripts/analysis/eval_seasonal_add.py                              # extends to nine weeks
python scripts/analysis/head_benchmark_channel_matched.py                 # fault detection accuracy
```

These commands write to `runs/` and replace the results stored there.

- The raw site export is not published. The processed dataset is included, so `build_canonical.py`
  reuses it.
- Trained models are not included because of their size (about 65-85 MB each). The evaluation scripts need them,
  so train first. `run_protocol.py train` skips models that already exist.
- `probe_eval.py` uses the models trained by `scripts/experiments/train_s0_final_recipe.sh`.
