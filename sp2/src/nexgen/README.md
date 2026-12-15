# NexGen Python Package

This is a quick module index for `src/nexgen/`. See the project-level README
for the system architecture, setup, and run instructions.

## Main modules

| Module | Purpose |
| --- | --- |
| `waymo.py`, `waymo_adapter.py` | Read Waymo scenarios and convert vehicle motion to simulator frames. |
| `topology.py`, `metrics.py` | Maintain the changing vehicle graph and calculate topology statistics. |
| `messages.py`, `sim.py` | Schedule messages, simulate queues and transmissions, and collect results. |
| `routing.py` | Provide shortest-path and greedy-only GPSR routing choices. |
| `aodv.py` | Provide the destination-only AODV route-discovery prototype. |
| `local_env.py` | Provide local observations, action masks, and rewards for learning policies. |
| `policies/` | Implement PPO and MAPPO using the shared PPO training core. |
| `evaluation.py` | Run baseline or learned policy providers with a shared seed and environment setup. |

The current AODV variant is a prototype, and the PPO/MAPPO implementations
still need controlled evaluation before any learning improvement is claimed.
