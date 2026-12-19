# NexGen Connected-Vehicle Routing

**Senior Project II**

This project studies message routing in connected-vehicle networks whose links
change as vehicles move. Waymo Open Motion vehicle trajectories drive the
network topology; message schedules and communication outcomes are simulated.
We compare conventional routing baselines with learned PPO and MAPPO policies.

This is a research prototype, not a radio testbed or production V2V system.
Waymo supplies vehicle motion, not V2V messages or measured radio outcomes.

## System architecture

```text
 Waymo Open Motion TFRecords          Message schedule
              |                       (CSV or generated)
              v                              |
        `waymo.py`                            |
              | parsed scenario               |
              v                               |
       `waymo_adapter.py`                     |
              | Waymo frames                  |
              +---------------+---------------+
                              |
                              v
                  +------------------------+
                  | `topology.py`          |
                  | moving vehicles and    |
                  | current distance links|
                  +-----------+------------+
                              |
                              v
 +--------------------+   +---------------------------+   +------------------+
 | `routing.py`       |-->|                           |<--| `aodv.py`        |
 | shortest path and  |   | `sim.py`                  |   | AODV prototype   |
 | greedy GPSR        |   | MessageSimulator          |   +------------------+
 +--------------------+   | queues, one-hop sends,    |
                          | loss, deadlines and hops  |
 `LocalRoutingEnv` ------>|                           |
 PPO / MAPPO actions     +-------------+-------------+
                                       |
                                       v
                           `SimulationResult` + metrics
                                       |
                                       v
                        summaries, CSVs and plots
```

The evaluation runner builds matched runs so methods can use the same scenario,
message schedule, and seeds. The simulator advances in 10 ms network steps;
vehicle positions update with the input frames (typically every 100 ms).
Shortest path uses the current global graph, GPSR is greedy-only, and AODV is a
destination-only prototype. The Gymnasium `LocalRoutingEnv` supplies local
observations, action masks, and rewards to PPO/MAPPO policies. MAPPO uses a
centralized critic during training; the project does not simulate a separate
vehicle-to-vehicle learned message channel.

## Algorithms and evaluation

| Method | Role and current scope |
| --- | --- |
| Shortest path | Global-graph fewest-hop reference baseline. |
| Greedy GPSR | Geographic greedy forwarding; no perimeter recovery. |
| AODV | Destination-only route-discovery prototype, not a complete AODV implementation. |
| PPO | Shared learned policy using local vehicle observations. |
| MAPPO | Shared PPO-style actor with a centralized critic during training. |

The expanded 50-vehicle held-out study covers 17 scenarios, 10 evaluation
seeds, five methods, and three simulated-loss settings (2,550 matched runs).
The learned-policy checkpoints use one training seed, so evaluation seeds do
not represent independent training runs. Learned-policy results are
preliminary and do not match the conventional routing baselines. Do not treat
similar PPO/MAPPO results as proof that multi-agent learning prevents
collisions or improves coordination. The aggregate summary is
[here](results/waymo_expanded_heldout_50m_seed0-9_hop_metrics/waymo_heldout_50m_summary.csv).

The paper's official validation results are available as the
[full-pool summary](results/waymo_official_validation/full_pool_summary.csv)
and [matched summary](results/waymo_official_validation/matched_summary.csv).
See the [results README](results/waymo_official_validation/README.md) for
what each file contains.

Simulated loss percentages and link settings are experiment parameters, not
measured radio conditions. Delivery rate is the fraction of scheduled messages
delivered; latency summaries are for delivered messages, so latency should be
read alongside delivery rate.

## Repository structure

```text
sp2/
├── README.md
├── pyproject.toml
├── uv.lock
├── data/
│   └── waymo/
│       └── scenario_selection_00000-00080.csv  # scenario metadata; no raw shards
├── scripts/
│   ├── train_waymo_policies.py
│   ├── run_waymo_evaluation.py
│   ├── summarize_waymo_evaluation.py
│   └── plot_waymo_development_validation.py
├── src/
│   └── nexgen/
│       ├── README.md                # package/module index
│       ├── waymo.py                 # TFRecord and scenario parsing
│       ├── waymo_adapter.py         # scenario tracks to simulation frames
│       ├── topology.py              # dynamic vehicle graph
│       ├── messages.py              # messages, schedules and events
│       ├── sim.py                   # message and mobility simulation
│       ├── metrics.py               # message and topology metrics
│       ├── routing.py               # shortest-path and greedy GPSR actions
│       ├── aodv.py                  # destination-only AODV prototype
│       ├── local_env.py             # Gymnasium routing environment
│       ├── evaluation.py            # matched evaluation helpers
│       └── policies/
│           ├── PPO.py
│           ├── MAPPO.py
│           └── _ppo_core.py
├── tests/
│   ├── test_waymo.py
│   ├── test_waymo_adapter.py
│   ├── test_topology.py
│   ├── test_sim.py
│   ├── test_message_sim.py
│   ├── test_routing.py
│   ├── test_aodv.py
│   ├── test_local_env.py
│   ├── test_ppo.py
│   ├── test_evaluation.py
│   ├── test_evaluation_summary.py
│   └── test_metrics.py
└── results/
    ├── waymo_official_validation/
    │   ├── README.md
    │   ├── full_pool_summary.csv
    │   └── matched_summary.csv
    ├── waymo_pilot_schedule.csv
    ├── waymo_pilot_summary.csv
    ├── waymo_development_validation/
    │   ├── waymo_development_validation_summary.csv
    │   └── waymo_development_validation.png
    ├── waymo_expanded_heldout_50m_seed0-9_hop_metrics/
    │   └── waymo_heldout_50m_summary.csv
    └── waymo_training_*/             # histories, manifests and summaries
```

Raw Waymo shards, trained checkpoints, and compressed per-run evaluation
records are not included. Obtain and use Waymo data under its applicable terms;
provide local data paths when running the scripts. Aggregate summaries and
training histories are retained; checkpoints and per-run `.json.gz` exports
are ignored by Git.

## Setup and tests

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -q
```

The test suite contains 67 tests. Tests validate simulator behavior and
evaluation plumbing; they do not establish learned-policy improvement on
unseen data.

## Train PPO and MAPPO

Training selects eligible training scenarios from the supplied index and
writes checkpoints and histories under `results/`:

```bash
uv run python scripts/train_waymo_policies.py \
  --selection-csv data/waymo/scenario_selection_00000-00080.csv \
  --raw-data-dir /path/to/waymo/raw \
  --episodes 100 \
  --seed 0
```

The default training configuration uses up to 50 agents, a 60 m connectivity
range, queue capacity 5, and zero simulated channel loss. Review the run
manifest and training history before comparing results.

## Evaluate routing methods

Evaluation runs methods on the same scenario schedule and seeds. Train policies
first or provide compatible checkpoints for PPO/MAPPO:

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

The runner records per-message outcomes and successful hops. Summarize a
directory of compressed evaluation outputs with:

```bash
uv run python scripts/summarize_waymo_evaluation.py results/evaluation-output
```

## Contributions and AI assistance

### Marcley Colin — Routing/simulation foundations and learning core

- `topology.py` (lines 1–189), `messages.py` (1–182), `metrics.py` (1–257), `sim.py` (1–659), `routing.py` (1–136), `aodv.py` (1–359)
- PPO/MAPPO files: `ppo_core.py` (1–836), `MAPPO.py` (1–26), `PPO.py` (1–3)
- Tests for the components above

### Alhassana Diallo — Waymo integration and experiment workflow

- `waymo.py` (lines 1–323), `waymo_adapter.py` (1–99), `local_env.py` (1–644), `evaluation.py` (1–397)
- Scripts: `train_waymo_policies.py` (1–326), `run_waymo_evaluation.py` (1–262), `summarize_waymo_evaluation.py` (1–181), `plot_waymo_development_validation.py` (1–134)
- Waymo, environment, and evaluation tests

## Use of AI tools

GitHub Copilot and ChatGPT helped us organize project tasks and debug specific
failures. For the cases below, they helped us trace the causes and suggest
fixes. We wrote and applied the code changes ourselves, then reran the
relevant tests to verify them.

1. **Rejecting a corrupt Waymo record**

   *Location:* `read_tfrecord_records`, lines 297–300 (`waymo.py`).

   While rewriting `read_tfrecord_records`, the bad-checksum test showed that a
   corrupted record was being accepted. Copilot traced the record parsing and
   checksum validation and pointed out that the payload CRC had to be verified
   before the record was yielded. After the fix, the test raised the expected
   `ValueError`.

   **Verification:** `uv run pytest -q tests/test_waymo.py::test_read_tfrecord_records_rejects_bad_checksum` — passed (2 parameterized cases).

2. **Converting Waymo timestamps to simulator time**

   *Location:* `scenario_to_frames`, lines 60–61 (`waymo_adapter.py`).

   The first adapter rewrite converted source timestamps straight to
   milliseconds. Input timestamps of `100.0` and `100.25` seconds became
   `100000` and `100250` ms, not the scenario-relative times `0` and `250` ms.
   Copilot traced the mismatch to the simulator clock, which needs to start at
   the scenario's first timestamp. The conversion now uses time elapsed since
   the first frame, and the adapter test confirms the expected `[0, 250]`
   result.

   **Verification:** `uv run pytest -q tests/test_waymo_adapter.py::test_scenario_to_frames_converts_time_and_vehicle_state` — passed.

3. **Rejecting an action for a nonexistent neighbor**

   *Location:* `LocalRoutingEnv.step`, action validation around lines 268–277
   (`local_env.py`).

   During the `step` rewrite, choosing a neighbor slot that didn't exist caused
   an `IndexError`. Copilot traced the action-to-neighbor lookup and suggested
   checking the selected slot before actions reach the simulator. A bounds
   check now runs before the simulator step. The unavailable-neighbor test
   passes, including its follow-up valid action.

   **Verification:** `uv run pytest -q tests/test_local_env.py::test_local_env_rejects_an_unavailable_neighbor_action` — passed.

4. **Keeping evaluation runs matched and seeded**

   *Location:* `run_matched_evaluations`, lines 325–329 (`evaluation.py`).

   While rewriting matched evaluation, we found that runs were not always
   getting the requested evaluation seed. Copilot traced the issue to the
   environment reset inside the method/seed loop. It suggested creating a
   fresh environment for each run and passing the seed to `reset`. After the
   change, the test confirms that every method reports the requested seed.

   **Verification:** `uv run pytest -q tests/test_evaluation.py::test_matched_runs_compare_baselines_on_the_same_seeded_schedule` — passed.
