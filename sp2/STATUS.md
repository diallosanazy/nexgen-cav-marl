# SP2 Project Status

## Implemented

- `waymo.py` reads Waymo TFRecord data, checks record CRC32C values, and parses
  scenario data.
- `waymo_adapter.py` turns scenario data into frames with positions in meters
  and simulator time in milliseconds.
- Waymo track IDs are used as device IDs within each scenario.
- `topology.py` updates vehicle positions and rebuilds links for each frame.
  Nodes stay saved when they are not in the current frame.
- `sim.py` connects Waymo frames, scheduled traffic, message delivery, and
  per-step routing actions. It returns message metrics and topology history.
- `messages.py` and `sim.py` handle message queues, one-hop sends, arrivals,
  channel loss, hop TTL, and late-delivery tracking.
- `MessageSchedule` supports repeating the same message schedule across
  policies. Channel-loss outcomes are reproducible from the seed and
  transmission details.
- `routing.py` has a global shortest-path reference and the simplified
  greedy-only GPSR option.
- `aodv.py` implements a destination-only AODV prototype with network-wide
  RREQ flooding. Control packet attempts are counted separately and use the
  configured loss.
- `local_env.py` provides fixed-size local observations and action masks for
  shared vehicle-routing policies.
- `policies/` contains the shared PPO trainer and a MAPPO wrapper with a
  centralized critic. Both support versioned, non-pickle checkpoints that
  preserve policy, optimizer, and random-generator state.
- `evaluation.py` runs policy factories on the same environment setup and seed,
  returning one `SimulationResult` per method and seed. It supports the
  shortest-path, greedy-only GPSR, AODV, and learned-policy providers.
- The separate project folder's [simulator specification](../../NexGen_SP2/docs/simulator_spec.md)
  records the team's selected destination-only AODV prototype as the final
  AODV comparison baseline for SP2. It omits expanding-ring searches,
  intermediate replies, RERR messages, and local repair; results will identify
  it as a prototype rather than claim protocol-complete AODV.

## Verification

- Full test suite: `uv run pytest -q` — **63 passed**.
- PPO checkpoint tests verify identical deterministic actions and matching
  continued training after restore. MAPPO tests verify checkpoint loading with
  its centralized critic and reject loading it as a PPO checkpoint.
- The matched-evaluation smoke test uses a synthetic three-vehicle line. The
  shortest-path, greedy-only GPSR, and AODV runs all deliver the scheduled
  message; PPO and MAPPO also run through the learned-policy adapter, and AODV
  control attempts appear separately in its metrics.
- This synthetic test verifies the evaluation plumbing, not learned-policy
  improvement or performance on real Waymo scenarios.
- The new Waymo runner completed a temporary smoke test on the development
  scenario below, using zero connectivity range and one shortest-path run. It
  read 53 selected tracks, ran to 19,800 ms, and wrote JSON results in a
  temporary folder. This checks the data-to-output path only; it is not a
  routing result.
- Two real records from a Waymo 20-second shard were previously checked. Each
  had 198 motion frames and ran through 1,971 network ticks; their track counts
  were 52 and 191.
- First matched pilot completed on scenario `dfce526ac2045493` using the
  approved 60 m range, 53 complete tracks, nine-message schedule, queue
  capacity 5, TTL 10, and seeds 0–4. Each loss setting has 15 runs (three
  methods by five seeds), or 45 scheduled message attempts per method.
- Results below report delivery across those five repeated schedules and
  mean latency over delivered messages. Reusing the same nine-message
  schedule across seeds does not make these 45 independent messages.

  | Simulated loss | Shortest path | Greedy GPSR | AODV prototype |
  | ---: | ---: | ---: | ---: |
  | 0% | 45/45 (100%), 22.2 ms | 45/45 (100%), 22.2 ms | 45/45 (100%), 66.7 ms |
  | 10% | 40/45 (88.9%), 22.2 ms | 37/45 (82.2%), 22.4 ms | 37/45 (82.2%), 502.7 ms |
  | 20% | 29/45 (64.4%), 21.0 ms | 24/45 (53.3%), 21.2 ms | 20/45 (44.4%), 568.5 ms |

- The zero-loss runs delivered every message without drops or missed
  deadlines. In the simulated-loss cases, shortest path delivered the most
  messages in this pilot. AODV had substantially more control traffic (2,440,
  3,152, and 3,746 attempts across its five runs at 0%, 10%, and 20% loss).
- These are initial results from one development scenario and one fixed
  schedule, not evidence that one method is generally best. The configured
  loss percentages are simulated probabilities, not measured V2V loss rates.
- Detailed run data is saved in compressed JSON:
  [0%](results/waymo_pilot_60m_loss_00.json.gz),
  [10%](results/waymo_pilot_60m_loss_10.json.gz), and
  [20%](results/waymo_pilot_60m_loss_20.json.gz). The compact comparison is in
  [waymo_pilot_summary.csv](results/waymo_pilot_summary.csv); the shared input
  schedule is [waymo_pilot_schedule.csv](results/waymo_pilot_schedule.csv).

## First Waymo pilot candidate

- The existing selection metadata marks scenario `dfce526ac2045493` in shard
  `00009` as a development scenario with at least 50 fully valid vehicle
  tracks. The current SP2 parser read it successfully: 199 frames over
  19,800 ms, with 53 tracks valid throughout.
- The raw frames contain 81–94 vehicles. Before running the current
  fixed-size environment, we chose to use all 53 complete tracks and set
  `max_agents=53`.
- Final pilot workflow: use all 53 complete tracks; first compare shortest
  path, greedy-only GPSR, and AODV; reuse one small, fixed, multi-message
  schedule for every method; calibrate a range on development data and freeze
  it for the comparison; use zero loss only for the initial routing check,
  then test nonzero loss levels.
- These workflow choices are final. The user approved these first-pilot
  settings:
  - Connectivity range: 60 m. In this candidate scenario, this connected all
    199 frames; the 50 m option connected 89.4%.
  - Traffic: 9 messages created at 0, 2,000, ..., 16,000 ms, each with a
    deadline 2,000 ms after creation. The fixed schedule is
    [results/waymo_pilot_schedule.csv](results/waymo_pilot_schedule.csv).
    Its nine distinct source/destination pairs are selected reproducibly from
    the 53 complete tracks; all are more than 60 m apart in the first frame
    (minimum 91.9 m) to exercise multi-hop routing.
  - Queue capacity: 5 messages per vehicle queue, a modest limit for this
    low-rate pilot rather than a queue-stress setting.
  - TTL: 10 successful hops, matching the current simulator behavior.
  - Channel loss: run 0% first, then 10% and 20% as controlled robustness
    cases. Use matched seeds 0 through 4 across methods and loss levels.
  - These loss percentages are simulation settings, not measured real-world
    V2V loss rates.
- Exploratory range check on the 53 complete tracks, with no channel loss:

  | Range | Mean degree | Median components | Frames connected |
  | ---: | ---: | ---: | ---: |
  | 20 m | 12.66 | 3 | 0% |
  | 30 m | 19.92 | 2 | 0% |
  | 40 m | 24.69 | 2 | 12.6% |
  | 50 m | 26.63 | 1 | 89.4% |
  | 60 m | 29.20 | 1 | 100% |

  These are scenario-specific topology measurements, not physical-range
  validation. The approved 60 m value is for this first pilot only.
- The [Waymo evaluation runner](scripts/run_waymo_evaluation.py) accepts these
  settings, supports shortest path, greedy-only GPSR, AODV, PPO, and MAPPO, and
  writes per-run JSON results. It defaults to all full-episode tracks; an
  optional track-ID CSV can select a fixed subset. Generated schedules are
  scenario-specific and shared across methods and seeds.

## PPO/MAPPO feasibility training and evaluation

- Both trainers completed 100 episodes with seed 0, cycling through the 11
  eligible `train` scenarios. The run used 50 tracks, 60 m connectivity,
  queue capacity 5, 0% channel loss, and nine messages per episode. The exact
  configuration is in
  [training_manifest.json](results/waymo_training_feasibility/training_manifest.json);
  episode histories and evaluation outputs are included in the repository.
  Generated `.npz` model checkpoints stay local and are excluded from Git; run
  the training command in the README to recreate them.
- Mean episode reward changed from -7.739 to -7.325 for PPO and from -8.354
  to -7.127 for MAPPO, comparing the first and last 20 episodes. This is one
  training seed and does not establish reliable learning or generalization.
- Evaluated three held-out scenarios (`4a63430816f60102`,
  `1dea9aa1ee58ed9b`, and `ad5451be9832d55c`), each with 50 tracks, the same
  nine-message scenario-specific schedule across methods, and seeds 0–4.
  Five methods were run at 0%, 10%, and 20% simulated channel loss: 225 runs
  total, with 135 scheduled message outcomes per method and loss level.
- Pooled held-out delivery results:

  | Method | 0% loss | 10% loss | 20% loss |
  | --- | ---: | ---: | ---: |
  | Shortest path | 135/135 (100.0%) | 115/135 (85.2%) | 90/135 (66.7%) |
  | Greedy GPSR | 135/135 (100.0%) | 111/135 (82.2%) | 91/135 (67.4%) |
  | AODV | 135/135 (100.0%) | 115/135 (85.2%) | 90/135 (66.7%) |
  | PPO | 20/135 (14.8%) | 15/135 (11.1%) | 8/135 (5.9%) |
  | MAPPO | 30/135 (22.2%) | 19/135 (14.1%) | 17/135 (12.6%) |

  The learned policies underperformed the routing baselines; no improvement
  claim is supported. AODV's delivered-message latency also rises sharply
  under simulated loss. The
  [compact summary](results/waymo_training_feasibility/waymo_heldout_evaluation_summary.csv)
  includes latency, deadline misses, and transmission counts. Detailed,
  validated compressed JSON runs are in
  [results/waymo_training_feasibility](results/waymo_training_feasibility/).

## PPO/MAPPO route-history experiments

- The previous-hop experiment added a per-neighbor indicator and retrained
  both policies for 100 episodes with seed 0 and the same 11 training
  scenarios, 50 tracks, 60 m range, queue capacity 5, and nine-message
  schedule. First-to-last-20-episode mean reward changed from -6.730 to -5.071
  for PPO and from -7.558 to -6.611 for MAPPO; this is only one seed.
- The previous-hop checkpoints were evaluated in 225 matched held-out runs
  across three scenarios, seeds 0–4, and 0%, 10%, and 20% channel loss:

  | Method | 0% loss | 10% loss | 20% loss |
  | --- | ---: | ---: | ---: |
  | Shortest path | 135/135 (100.0%) | 115/135 (85.2%) | 90/135 (66.7%) |
  | Greedy GPSR | 135/135 (100.0%) | 111/135 (82.2%) | 91/135 (67.4%) |
  | AODV | 135/135 (100.0%) | 115/135 (85.2%) | 90/135 (66.7%) |
  | PPO | 10/135 (7.4%; original 20) | 6/135 (4.4%; original 15) | 7/135 (5.2%; original 8) |
  | MAPPO | 45/135 (33.3%; original 30) | 24/135 (17.8%; original 19) | 16/135 (11.9%; original 17) |

  Results were mixed: MAPPO improved at 0% and 10% loss but not 20%; PPO
  regressed at all three loss levels. Both policies remained far below the
  baselines, so these one-seed results do not support an overall improvement
  claim. The
  [summary CSV](results/waymo_training_previous_hop/waymo_heldout_evaluation_summary.csv)
  and compressed per-run JSONs are in
  [results/waymo_training_previous_hop](results/waymo_training_previous_hop/).
- A deterministic seed-0 trace on training scenario `84d2adfd7a6721bb` still
  showed multi-node cycles: PPO delivered 2/9 messages in 76 attempts, while
  MAPPO delivered 4/9 in 65 attempts. A PPO route repeated `2190 -> 2194`;
  a MAPPO route repeated `2172 -> 2199 -> 2132`. A one-step previous-hop
  indicator does not expose every loop.
- A follow-up added a visited-neighbor indicator as a seventh value per
  neighbor; it remains informational and does not prohibit route revisits.
  The observation size is now 353 for 50 agents, so fresh checkpoints are
  required. Both models completed another 100 episodes with seed 0 and the
  same training setup. First-to-last-20-episode mean reward changed from
  -7.647 to -6.113 for PPO and from -8.053 to -6.098 for MAPPO.
- The visited-neighbor checkpoints completed the same 225 matched held-out
  runs. Pooled delivery results were:

  | Method | 0% loss | 10% loss | 20% loss |
  | --- | ---: | ---: | ---: |
  | Shortest path | 135/135 (100.0%) | 115/135 (85.2%) | 90/135 (66.7%) |
  | Greedy GPSR | 135/135 (100.0%) | 111/135 (82.2%) | 91/135 (67.4%) |
  | AODV | 135/135 (100.0%) | 115/135 (85.2%) | 90/135 (66.7%) |
  | PPO | 20/135 (14.8%) | 14/135 (10.4%) | 7/135 (5.2%) |
  | MAPPO | 35/135 (25.9%) | 26/135 (19.3%) | 18/135 (13.3%) |

  MAPPO improved modestly over the original feasibility run; PPO was similar
  or slightly worse. Both still trail all baselines. The route trace still
  selected previously visited neighbors frequently (33 PPO and 50 MAPPO
  choices) and contained repeated cycles, so this feature alone has not
  resolved the behavior. The
  [visited-neighbor summary CSV](results/waymo_training_visited_neighbor/waymo_heldout_evaluation_summary.csv)
  and compressed per-run JSONs are in
  [results/waymo_training_visited_neighbor](results/waymo_training_visited_neighbor/).

## Distance-progress reward experiment

- Added an optional distance-progress reward for successful message
  transmissions. It rewards a next hop that reduces Euclidean distance to the
  destination and penalizes one that increases it; the weight defaults to
  `0.0`, preserving the existing behavior.
- PPO and MAPPO were each trained for 100 episodes with reward weight `0.25`
  for seeds 0–2. Matched no-progress controls used weight `0.0` and the same
  training scenarios and pilot settings.
- Evaluated each checkpoint on the same three held-out scenarios, using the
  same 50 tracks and nine-message schedules, evaluator seeds 0–4, and 0%
  simulated channel loss. Each training seed has 135 scheduled message
  outcomes per method.

  | Training seed | PPO control | PPO progress | MAPPO control | MAPPO progress |
  | ---: | ---: | ---: | ---: | ---: |
  | 0 | 20/135 | 5/135 | 35/135 | 20/135 |
  | 1 | 15/135 | 10/135 | 20/135 | 15/135 |
  | 2 | 20/135 | 15/135 | 0/135 | 5/135 |
  | All seeds | 55/405 (13.6%) | 30/405 (7.4%) | 55/405 (13.6%) | 40/405 (9.9%) |

  The progress reward did not improve pooled held-out delivery in this
  experiment. Keep its default at `0.0`; these results cover only three
  held-out scenarios at 0% simulated loss and do not establish a general
  effect. The
  [paired comparison CSV](results/waymo_training_distance_control/waymo_distance_progress_paired_comparison.csv)
  and [control summary CSV](results/waymo_training_distance_control/waymo_heldout_evaluation_summary.csv)
  are saved with the compressed per-run evaluations in
  [results/waymo_training_distance_control](results/waymo_training_distance_control/).

## Development-scenario validation

- Evaluated both locally available development scenarios eligible for 50
  vehicles: `dfce526ac2045493` and `55e1c453a5d9724f`. The original pilot
  scenario was rerun with 50 tracks so both scenarios use the same cap,
  connectivity range (60 m), queue capacity (5), and traffic settings.
- Each scenario used nine scenario-specific messages at 2-second intervals,
  2-second deadlines, TTL 10, and seeds 0–4. The same schedule was reused for
  shortest path, greedy GPSR, and the destination-only AODV prototype at 0%,
  10%, and 20% simulated channel loss: 90 runs total.
- All recorded topology snapshots were connected at 60 m. All methods
  delivered 90/90 messages at 0% loss. At nonzero loss, pooled delivery was:

  | Simulated loss | Shortest path | Greedy GPSR | AODV prototype | AODV control attempts/run |
  | ---: | ---: | ---: | ---: | ---: |
  | 0% | 90/90 (100.0%) | 90/90 (100.0%) | 90/90 (100.0%) | 458.5 |
  | 10% | 73/90 (81.1%) | 76/90 (84.4%) | 69/90 (76.7%) | 571.0 |
  | 20% | 56/90 (62.2%) | 59/90 (65.6%) | 58/90 (64.4%) | 796.8 |

- The first scenario's nine source/destination pairs all started more than
  60 m apart. In the second, seven of nine did; two started within range, with
  the closest at 53.95 m. This scenario-specific schedule therefore includes
  two messages that can start as direct-link traffic rather than multi-hop.
- These are development checks on two scenarios, not research-scale results.
  The
  [summary CSV](results/waymo_development_validation/waymo_development_validation_summary.csv),
  [plot](results/waymo_development_validation/waymo_development_validation.png),
  and compressed per-run JSONs are in
  [results/waymo_development_validation](results/waymo_development_validation/).

## Visited-neighbor penalty pilot

- Added an optional training reward penalty for attempting to send a message to
  a neighbor already visited by that message. The setting defaults to `0.0`;
  it does not mask actions or prohibit revisits.
- Trained PPO and MAPPO for 100 episodes each with seed 0, using the same 11
  eligible training scenarios, 50 tracks, 60 m range, queue capacity 5, nine
  messages per episode, and 0% channel loss. Compared the default weight
  (`0.0`) with an exploratory weight (`0.1`).
- Evaluated each pair of checkpoints on both development scenarios using 50
  tracks, 60 m range, queue capacity 5, the same nine-message schedule per
  scenario, seeds 0–4, and 0% simulated loss. Each condition has 50 runs total:
  five methods across five seeds on each of two scenarios. The two conditions
  used identical schedules, and their shortest-path, GPSR, and AODV baseline
  metrics matched exactly.
- Each learned method has 90 scheduled message outcomes across the two
  scenarios. Latency below is averaged over delivered messages; transmission
  attempts are the mean per run.

  | Method | Penalty 0.0: delivered, latency, data/control attempts per run | Penalty 0.1: delivered, latency, data/control attempts per run |
  | --- | ---: | ---: |
  | Shortest path | 90/90 (100%), 19.4 ms, 17.5/0 | 90/90 (100%), 19.4 ms, 17.5/0 |
  | Greedy GPSR | 90/90 (100%), 19.4 ms, 17.5/0 | 90/90 (100%), 19.4 ms, 17.5/0 |
  | AODV prototype | 90/90 (100%), 58.3 ms, 17.5/458.5 | 90/90 (100%), 58.3 ms, 17.5/458.5 |
  | PPO | 20/90 (22.2%), 42.5 ms, 70.0/0 | 5/90 (5.6%), 30.0 ms, 86.5/0 |
  | MAPPO | 15/90 (16.7%), 33.3 ms, 80.0/0 | 10/90 (11.1%), 45.0 ms, 84.5/0 |

- The `0.1` setting reduced delivery for both learned methods and increased
  their mean data-transmission attempts per run in this pilot. Do not adopt it
  as an improvement; keep the default at `0.0`. This is a one-training-seed
  development check on two scenarios at zero loss, not a generalization claim.
  AODV behavior was not changed.
- Training manifests and history CSVs are in
  [results/waymo_training_visited_penalty](results/waymo_training_visited_penalty/).
  Checkpoints and large per-scenario evaluation JSONs remain local and are not
  included in the handoff branch.

## Expanded 50-vehicle held-out evaluation

- Completed 2,550 matched runs: 17 held-out scenarios, 10 evaluation seeds,
  five methods, and 0%, 10%, and 20% simulated channel loss. Each method/loss
  has 1,530 scheduled message outcomes. The same scenario-specific schedules
  were used across methods and seeds.
- Pooled results (latency is averaged over delivered messages; deadline-miss
  rate is over all scheduled messages; attempts are means per run):

  | Loss | Method | Delivered | Mean latency (ms) | Deadline misses | Data/control attempts per run |
  | ---: | --- | ---: | ---: | ---: | ---: |
  | 0% | Shortest path | 99.3% | 76.0 | 1.3% | 17.4/0.0 |
  | 0% | Greedy GPSR | 99.3% | 147.1 | 2.6% | 17.6/0.0 |
  | 0% | AODV prototype | 99.3% | 117.8 | 1.3% | 17.4/531.7 |
  | 0% | PPO | 13.7% | 32.4 | 86.3% | 63.7/0.0 |
  | 0% | MAPPO | 12.4% | 36.3 | 87.6% | 81.4/0.0 |
  | 10% | Shortest path | 81.7% | 81.0 | 18.9% | 16.5/0.0 |
  | 10% | Greedy GPSR | 80.7% | 116.6 | 20.5% | 16.6/0.0 |
  | 10% | AODV prototype | 81.4% | 445.7 | 24.2% | 16.4/628.7 |
  | 10% | PPO | 7.0% | 31.5 | 93.0% | 43.6/0.0 |
  | 10% | MAPPO | 8.8% | 35.6 | 91.2% | 54.9/0.0 |
  | 20% | Shortest path | 67.2% | 77.2 | 33.3% | 15.5/0.0 |
  | 20% | Greedy GPSR | 63.7% | 97.6 | 37.1% | 15.6/0.0 |
  | 20% | AODV prototype | 65.4% | 989.9 | 49.2% | 15.5/771.4 |
  | 20% | PPO | 4.1% | 377.0 | 96.1% | 32.0/0.0 |
  | 20% | MAPPO | 4.3% | 36.2 | 95.7% | 39.3/0.0 |

- These learned-policy results use one training seed and 11 training
  scenarios; the 10 evaluation seeds do not represent independent training
  runs. Treat the learned-policy comparison as preliminary. The CSV's
  `mean_run_p95_latency_ms` is the mean of per-run p95 values, not a pooled
  percentile.
- Repeated the same 2,550 runs with per-message hop export. The compressed
  outputs contain 22,950 message records; the summary's mean hop count is
  weighted across delivered messages and excludes messages that did not arrive.
  Failed messages still retain their successful hops before failure.

  | Loss | Shortest path | Greedy GPSR | AODV prototype | PPO | MAPPO |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0% | 1.94 | 1.95 | 1.94 | 3.24 | 3.63 |
  | 10% | 1.90 | 1.90 | 1.92 | 3.15 | 3.56 |
  | 20% | 1.87 | 1.86 | 1.86 | 2.94 | 3.62 |

  This metric is conditional on successful delivery, so read it alongside
  delivery ratio: the learned methods delivered far fewer messages, and their
  hop averages describe only that smaller successful subset.
- The hop-augmented aggregate summary CSV is included at
  [waymo_heldout_50m_summary.csv](results/waymo_expanded_heldout_50m_seed0-9_hop_metrics/waymo_heldout_50m_summary.csv).
  The original and hop-augmented per-run JSONs and their workstation-specific
  evaluation manifests remain local.

## Still to do

- The current 81 shards (`00000`-`00080`) contain 5,789 unique scenarios
  (4,050 train, 866 development, 873 held-out); 2,312 are eligible at 8
  vehicles (1,617/345/350), 630 at 20 (440/93/97), and 105 at 50 (73/15/17),
  with eligible split counts ordered train/development/held-out. Thirteen
  scenarios have frame-count mismatches. The 50-vehicle selection now meets
  the planned minimum of 100 total and 15 in each split. The regenerated
  selection is
  `data/waymo/scenario_selection_00000-00080.csv`. Meeting the
  selection threshold alone is not evidence of routing performance or
  generalization.
- The AODV scope is settled for SP2: use the destination-only implementation
  as the final AODV comparison baseline, while labeling it as a prototype
  because it omits full route-maintenance features. Full protocol-complete
  AODV is outside the current project scope unless the team reopens that
  decision.
- Keep the static plot for quantitative results. A route-level simulator
  animation is optional presentation work, not a prerequisite for the planned
  evaluation.

## Current assumptions

- Each vehicle track ID is converted to a string and used as a device ID within
  its scenario. Waymo track IDs are not treated as global vehicle IDs.
- The approved pilot uses TTL 10, which counts successful hops as implemented.
- New topology devices start with a transmission-loss value of `0.0`; the
  message simulator uses a separate configurable per-hop loss value.

Next TODO: diagnose the learned policies' observations, reward shaping, and
training behavior, then decide whether more training seeds are needed. Full
test suite passed: 67 tests.
