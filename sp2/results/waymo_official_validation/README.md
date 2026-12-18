# Official validation results

These files contain the aggregate results used in the paper's validation tables.

- `full_pool_summary.csv` contains the 8- and 20-vehicle full-pool results.
- `matched_summary.csv` contains the matched results at 8, 20, and 50 vehicles.

The rows come from the `Chart data` sheet in `waymo_metrics_by_vehicle_and_policy.xlsx`. Only the official validation runs are included. Development runs and earlier pilots are left out.

Latency and hop averages use delivered messages only. These files contain summary metrics, not raw Waymo trajectories.

The method names match the paper. `BFS / shortest path` is labeled `BFS` in the workbook. `GPSR` is labeled `Greedy GPSR`, and `AODV prototype` is labeled `AODV`.
