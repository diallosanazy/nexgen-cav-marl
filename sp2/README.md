# Senior Project II

This workspace contains the NexGen connected-vehicle routing simulator for the
second semester of the capstone project. The current implementation connects
Waymo motion data to a message simulator and includes routing baselines, a
local-observation learning environment, PPO/MAPPO trainers, and matched-run
evaluation helpers.

## Run the tests

From this directory:

```bash
uv sync
uv run pytest -q
```

See [STATUS.md](STATUS.md) for verified progress, open research decisions, and
the current limits of the evaluation results. The source package's
[README](src/nexgen/README.md) describes the main modules.

## Train PPO and MAPPO

The feasibility runner uses eligible `train` scenarios from the supplied
selection CSV, keeps 50 complete tracks per scenario, and saves training
history and checkpoints:

```bash
uv run python scripts/train_waymo_policies.py \
  --selection-csv /path/to/scenario_selection_00000-00009.csv \
  --raw-data-dir /path/to/waymo/raw \
  --episodes 100 \
  --seed 0
```

Training creates local `.npz` checkpoints under `results/`; these model files
are excluded from Git. Run training before the learned-policy evaluation
example below, or provide your own compatible checkpoints.

The current 100-episode, single-seed run is exploratory only; the learned
policies did not match the routing baselines on the held-out scenarios. See
[STATUS.md](STATUS.md) for the measured results and remaining validation work.

The Waymo evaluation runner can read a fixed schedule CSV or generate a
reproducible scenario-specific schedule. For learned policies, include the
checkpoint options and method names:

```bash
uv run python scripts/run_waymo_evaluation.py \
  --shard /path/to/scenario-shard.tfrecord \
  --scenario-id SCENARIO_ID \
  --max-agents 50 \
  --connectivity-range-m 60 \
  --queue-capacity 5 \
  --loss-probability 0 \
  --seeds 0 1 2 3 4 \
  --methods shortest_path gpsr aodv ppo mappo \
  --ppo-checkpoint results/waymo_training_feasibility/ppo_seed_0.npz \
  --mappo-checkpoint results/waymo_training_feasibility/mappo_seed_0.npz \
  --output results/learned-policy-evaluation.json
```

The development-scenario results and remaining Waymo limits are documented in
[STATUS.md](STATUS.md). The distance-progress reward remains disabled by
default; the local Waymo sample is not large enough for research-scale claims.

Generate the development-results plot after running the evaluations:

```bash
uv run python scripts/plot_waymo_development_validation.py
```

The next TODO is to review the AODV prototype scope with the team and obtain
additional authorized Waymo shards before making broader claims. Full test
suite passed: 63 tests.
