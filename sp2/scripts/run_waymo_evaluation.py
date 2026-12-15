#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nexgen.evaluation import (
    aodv_policy_factory,
    gpsr_greedy_only_policy_factory,
    learned_policy_factory,
    load_waymo_scenario_frames,
    make_scenario_message_schedule,
    read_message_schedule_csv,
    run_matched_evaluations,
    shortest_path_policy_factory,
)
from nexgen.local_env import LocalRoutingEnv
from nexgen.metrics import TopologySnapshot
from nexgen.policies.MAPPO import MAPPOTrainer
from nexgen.policies.PPO import PPOTrainer
from nexgen.topology import Topology


def _read_track_ids(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "track_id" not in reader.fieldnames:
            raise ValueError(f"{path}: CSV file must contain a track_id column")
        track_ids = tuple(
            (row.get("track_id") or "").strip()
            for row in reader
        )
    if not track_ids or any(not track_id for track_id in track_ids):
        raise ValueError(f"{path}: provide at least one non-empty track ID")
    if len(track_ids) != len(set(track_ids)):
        raise ValueError(f"{path}: track IDs must be unique")
    return track_ids


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run matched routing baselines on one Waymo scenario."
    )
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--schedule-csv", type=Path)
    parser.add_argument("--track-ids-csv", type=Path)
    parser.add_argument("--max-agents", type=int)
    parser.add_argument("--connectivity-range-m", type=float, required=True)
    parser.add_argument("--queue-capacity", type=int, required=True)
    parser.add_argument("--loss-probability", type=float, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--methods",
        choices=("shortest_path", "gpsr", "aodv", "ppo", "mappo"),
        nargs="+",
        default=("shortest_path", "gpsr", "aodv"),
    )
    parser.add_argument("--ppo-checkpoint", type=Path)
    parser.add_argument("--mappo-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _validate_trainer_dimensions(
    trainer: PPOTrainer,
    observation: dict[str, object],
    info: dict[str, object],
    method: str,
) -> None:
    agent_features = observation.get("agent_features")
    action_mask = observation.get("action_mask")
    global_state = info.get("global_state")
    if not hasattr(agent_features, "shape") or not hasattr(action_mask, "shape"):
        raise ValueError("environment observation is missing policy dimensions")
    if trainer.observation_size != agent_features.shape[1]:
        raise ValueError(f"{method} checkpoint observation size does not match")
    if trainer.action_count != action_mask.shape[1]:
        raise ValueError(f"{method} checkpoint action count does not match")
    if trainer.centralized_critic:
        if not hasattr(global_state, "__len__"):
            raise ValueError("environment info is missing its global state")
        if trainer.critic_input_size != len(global_state):
            raise ValueError(f"{method} checkpoint critic size does not match")


def _snapshot_to_dict(snapshot: TopologySnapshot) -> dict[str, object]:
    return {
        "timestamp_ms": snapshot.timestamp_ms,
        "device_count": snapshot.device_count,
        "link_count": snapshot.link_count,
        "density": snapshot.density,
        "degree_by_device": dict(snapshot.degree_by_device),
        "mean_degree": snapshot.mean_degree,
        "connected_components": snapshot.connected_components,
        "links_added": snapshot.links_added,
        "links_removed": snapshot.links_removed,
    }


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    track_ids = (
        _read_track_ids(args.track_ids_csv)
        if args.track_ids_csv is not None
        else None
    )
    frames, selected_track_ids = load_waymo_scenario_frames(
        args.shard,
        args.scenario_id,
        track_ids,
        max_track_count=args.max_agents,
    )
    # Create one schedule before the method/seed loop so comparisons stay matched.
    schedule = (
        read_message_schedule_csv(args.schedule_csv)
        if args.schedule_csv is not None
        else make_scenario_message_schedule(frames, selected_track_ids)
    )
    if len(selected_track_ids) < 2:
        raise ValueError("at least two selected vehicle tracks are required")
    if any(seed < 0 for seed in args.seeds):
        raise ValueError("evaluation seeds must be non-negative")
    if len(args.methods) != len(set(args.methods)):
        raise ValueError("method names must be unique")
    if "ppo" in args.methods and args.ppo_checkpoint is None:
        raise ValueError("--ppo-checkpoint is required when evaluating PPO")
    if "mappo" in args.methods and args.mappo_checkpoint is None:
        raise ValueError("--mappo-checkpoint is required when evaluating MAPPO")
    if args.ppo_checkpoint is not None and "ppo" not in args.methods:
        raise ValueError("--ppo-checkpoint requires ppo in --methods")
    if args.mappo_checkpoint is not None and "mappo" not in args.methods:
        raise ValueError("--mappo-checkpoint requires mappo in --methods")

    def environment_factory() -> LocalRoutingEnv:
        return LocalRoutingEnv(
            topology_factory=lambda: Topology(
                {},
                {},
                {},
                args.connectivity_range_m,
            ),
            message_schedule=schedule,
            queue_capacity=args.queue_capacity,
            per_hop_loss_probability=args.loss_probability,
            frames=frames,
            max_agents=len(selected_track_ids),
            max_ttl_hops=max(message.ttl_hops for message in schedule.messages),
            max_deadline_ms=max(
                1,
                max(
                    message.deadline_ms - message.created_at_ms
                    for message in schedule.messages
                ),
            ),
        )

    available_policies = {
        "shortest_path": shortest_path_policy_factory(),
        "gpsr": gpsr_greedy_only_policy_factory(),
        "aodv": aodv_policy_factory(),
    }
    if "ppo" in args.methods or "mappo" in args.methods:
        probe_env = environment_factory()
        try:
            probe_observation, probe_info = probe_env.reset(seed=args.seeds[0])
        finally:
            probe_env.close()
        if args.ppo_checkpoint is not None:
            ppo = PPOTrainer.from_checkpoint(args.ppo_checkpoint)
            _validate_trainer_dimensions(
                ppo,
                probe_observation,
                probe_info,
                "PPO",
            )
            available_policies["ppo"] = learned_policy_factory(ppo)
        if args.mappo_checkpoint is not None:
            mappo = MAPPOTrainer.from_checkpoint(args.mappo_checkpoint)
            _validate_trainer_dimensions(
                mappo,
                probe_observation,
                probe_info,
                "MAPPO",
            )
            available_policies["mappo"] = learned_policy_factory(mappo)
    policy_factories = {
        method: available_policies[method] for method in args.methods
    }
    runs = run_matched_evaluations(
        environment_factory,
        policy_factories,
        args.seeds,
    )

    output = {
        "scenario_id": args.scenario_id,
        "shard": str(args.shard.resolve()),
        "track_ids": list(selected_track_ids),
        "settings": {
            "connectivity_range_m": args.connectivity_range_m,
            "queue_capacity": args.queue_capacity,
            "max_agents": len(selected_track_ids),
            "loss_probability": args.loss_probability,
            "seeds": args.seeds,
            "methods": list(args.methods),
            "schedule_source": (
                str(args.schedule_csv)
                if args.schedule_csv is not None
                else "generated_from_scenario"
            ),
            "schedule": [
                {
                    "message_id": message.message_id,
                    "source": message.source,
                    "destination": message.destination,
                    "created_at_ms": message.created_at_ms,
                    "deadline_ms": message.deadline_ms,
                    "ttl_hops": message.ttl_hops,
                }
                for message in schedule.messages
            ],
        },
        "runs": [
            {
                "method": run.method,
                "seed": run.seed,
                "final_time_ms": run.result.final_time_ms,
                "metrics": run.result.metrics,
                # Save packet hops so the aggregate can be checked later.
                "message_hops": [
                    {
                        "message_id": message.message_id,
                        "status": message.status.value,
                        "hop_count": message.hop_count,
                    }
                    for message in run.result.messages
                ],
                "topology_summary": run.result.topology_summary,
                "topology_history": [
                    _snapshot_to_dict(snapshot)
                    for snapshot in run.result.topology_history
                ],
            }
            for run in runs
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(output, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(f"Saved {len(runs)} matched runs to {args.output}")


if __name__ == "__main__":
    main()
