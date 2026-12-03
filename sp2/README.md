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

The current 81-shard scenario-selection index is included at
[data/waymo/scenario_selection_00000-00080.csv](data/waymo/scenario_selection_00000-00080.csv).
The raw Waymo shards are not included and must be supplied locally.

The current 100-episode, single-seed run is exploratory only; the learned
policies did not match the routing baselines on the held-out scenarios. See
[STATUS.md](STATUS.md) for the measured results and remaining validation work.

The optional `--visited-neighbor-penalty` training setting (default `0`) can be
used for a development-only loop-reduction experiment; compare it on
development scenarios before deciding whether to use it for held-out runs.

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

Evaluation JSON includes each message's status and successful hop count, plus
the mean hop count for delivered messages. To summarize a directory of
compressed matched-evaluation outputs, run:

```bash
uv run python scripts/summarize_waymo_evaluation.py results/evaluation-output
```

The summary CSV reports mean hops per delivered message, excluding messages
that did not arrive; the per-message records retain hop counts for failed
messages as well.
The handoff branch includes the aggregate summary CSV, but not the full
per-run JSON exports or their workstation-specific evaluation manifest.

The development-scenario results and remaining Waymo limits are documented in
[STATUS.md](STATUS.md). The distance-progress reward remains disabled by
default. The current local Waymo selection meets the planned minimum of eligible
50-vehicle scenarios. A broad 17-scenario held-out comparison is complete;
interpret PPO/MAPPO results as preliminary because the available policies use
one training seed. The completed rerun also exports per-message successful
hops. See [STATUS.md](STATUS.md) for results and limitations.

Generate the development-results plot after running the evaluations:

```bash
uv run python scripts/plot_waymo_development_validation.py
```

The initial local Waymo pilot uses the existing destination-only AODV
route-discovery prototype as a restricted baseline; it is not a complete AODV
implementation. The current 81 20-second shards (`00000`-`00080`) meet the
planned minimum for 50-vehicle scenario selection. The broad held-out
evaluation and hop-count-enhanced repeat using this sample are complete. See
[STATUS.md](STATUS.md) for the current counts, results, and remaining limits.
Full test suite passed: 67 tests.
