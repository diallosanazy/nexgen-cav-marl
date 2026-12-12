#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nexgen.evaluation import (
    filter_scenario_frames,
    make_scenario_message_schedule,
)
from nexgen.local_env import LocalRoutingEnv, RewardWeights
from nexgen.messages import MessageSchedule
from nexgen.policies.MAPPO import MAPPOTrainer
from nexgen.policies.PPO import PPOTrainer
from nexgen.topology import Topology
from nexgen.waymo import read_scenarios
from nexgen.waymo_adapter import WaymoFrame


@dataclass(frozen=True, slots=True)
class TrainingScenario:
    scenario_id: str
    frames: tuple[WaymoFrame, ...]
    track_ids: tuple[str, ...]
    schedule: MessageSchedule


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train PPO and MAPPO on eligible Waymo train scenarios."
    )
    parser.add_argument("--selection-csv", type=Path, required=True)
    parser.add_argument("--raw-data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "waymo_training_feasibility",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-agents", type=int, default=50)
    parser.add_argument("--connectivity-range-m", type=float, default=60.0)
    parser.add_argument("--queue-capacity", type=int, default=5)
    parser.add_argument("--loss-probability", type=float, default=0.0)
    parser.add_argument("--distance-progress-reward", type=float, default=0.0)
    # Keep this off by default so existing training behavior stays the same.
    parser.add_argument("--visited-neighbor-penalty", type=float, default=0.0)
    return parser


def _read_training_scenarios(
    selection_csv: Path,
    raw_data_dir: Path,
    max_agents: int,
) -> tuple[TrainingScenario, ...]:
    required_fields = {"shard", "scenario_id", "split", "eligible_50"}
    with selection_csv.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{selection_csv}: CSV file has no header")
        missing_fields = required_fields - set(reader.fieldnames)
        if missing_fields:
            raise ValueError(
                f"{selection_csv}: missing columns "
                + ", ".join(sorted(missing_fields))
            )
        selected_rows = [
            row
            for row in reader
            if row["split"].strip() == "train"
            and row["eligible_50"].strip().lower() == "true"
        ]

    if not selected_rows:
        raise ValueError(
            f"{selection_csv}: no eligible training scenarios were found"
        )
    scenario_ids = [row["scenario_id"].strip() for row in selected_rows]
    if any(not scenario_id for scenario_id in scenario_ids):
        raise ValueError(f"{selection_csv}: an eligible scenario ID is empty")
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError(f"{selection_csv}: eligible scenario IDs are not unique")

    rows_by_shard: dict[str, list[str]] = {}
    for row in selected_rows:
        shard_name = row["shard"].strip()
        if not shard_name:
            raise ValueError(f"{selection_csv}: an eligible shard name is empty")
        rows_by_shard.setdefault(shard_name, []).append(
            row["scenario_id"].strip()
        )

    loaded: dict[str, TrainingScenario] = {}
    # Read each shard once, then keep only the selected scenarios from it.
    for shard_name, wanted_ids in rows_by_shard.items():
        shard_path = raw_data_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Waymo shard was not found: {shard_path}")
        pending_ids = set(wanted_ids)
        for _, scenario in read_scenarios([shard_path]):
            if scenario.scenario_id not in pending_ids:
                continue
            frames, track_ids = filter_scenario_frames(
                scenario,
                max_track_count=max_agents,
            )
            schedule = make_scenario_message_schedule(frames, track_ids)
            loaded[scenario.scenario_id] = TrainingScenario(
                scenario_id=scenario.scenario_id,
                frames=frames,
                track_ids=track_ids,
                schedule=schedule,
            )
            pending_ids.remove(scenario.scenario_id)
        if pending_ids:
            raise ValueError(
                f"scenarios were not found in {shard_path}: "
                + ", ".join(sorted(pending_ids))
            )

    return tuple(loaded[scenario_id] for scenario_id in scenario_ids)


def _make_environment(
    scenario: TrainingScenario,
    *,
    connectivity_range_m: float,
    queue_capacity: int,
    loss_probability: float,
    distance_progress_reward: float,
    visited_neighbor_penalty: float,
    max_agents: int,
) -> LocalRoutingEnv:
    return LocalRoutingEnv(
        topology_factory=lambda: Topology(
            {},
            {},
            {},
            connectivity_range_m,
        ),
        message_schedule=scenario.schedule,
        queue_capacity=queue_capacity,
        per_hop_loss_probability=loss_probability,
        frames=scenario.frames,
        max_agents=max_agents,
        max_ttl_hops=max(
            message.ttl_hops for message in scenario.schedule.messages
        ),
        max_deadline_ms=max(
            message.deadline_ms - message.created_at_ms
            for message in scenario.schedule.messages
        ),
        reward_weights=RewardWeights(
            distance_progress=distance_progress_reward,
            visited_neighbor_penalty=visited_neighbor_penalty,
        ),
    )


def _train_model(
    model_name: str,
    scenarios: tuple[TrainingScenario, ...],
    args: argparse.Namespace,
) -> tuple[Path, Path]:
    probe_env = _make_environment(
        scenarios[0],
        connectivity_range_m=args.connectivity_range_m,
        queue_capacity=args.queue_capacity,
        loss_probability=args.loss_probability,
        distance_progress_reward=args.distance_progress_reward,
        visited_neighbor_penalty=args.visited_neighbor_penalty,
        max_agents=args.max_agents,
    )
    try:
        observation, info = probe_env.reset(seed=args.seed)
    finally:
        probe_env.close()

    training_options = {
        "observation_size": observation["agent_features"].shape[1],
        "action_count": observation["action_mask"].shape[1],
        "seed": args.seed,
    }
    if model_name == "ppo":
        trainer = PPOTrainer(**training_options)
    elif model_name == "mappo":
        trainer = MAPPOTrainer(
            **training_options,
            global_state_size=len(info["global_state"]),
        )
    else:
        raise ValueError(f"unknown model {model_name}")

    checkpoint_path = args.output_dir / f"{model_name}_seed_{args.seed}.npz"
    history_path = (
        args.output_dir / f"{model_name}_training_seed_{args.seed}.csv"
    )
    if checkpoint_path.exists() or history_path.exists():
        raise FileExistsError(
            f"training output already exists for {model_name}, seed {args.seed}"
        )

    fields = (
        "episode",
        "scenario_id",
        "seed",
        "episode_reward",
        "mean_return",
        "steps",
        "actor_loss",
        "critic_loss",
        "entropy",
        "agent_decisions",
    )
    with history_path.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        # Cycle through scenarios so training is spread across the split.
        for episode in range(args.episodes):
            scenario = scenarios[episode % len(scenarios)]
            env = _make_environment(
                scenario,
                connectivity_range_m=args.connectivity_range_m,
                queue_capacity=args.queue_capacity,
                loss_probability=args.loss_probability,
                distance_progress_reward=args.distance_progress_reward,
                visited_neighbor_penalty=args.visited_neighbor_penalty,
                max_agents=args.max_agents,
            )
            try:
                metrics = trainer.train_episode(
                    env,
                    seed=args.seed + episode,
                )
            finally:
                env.close()
            writer.writerow(
                {
                    "episode": episode + 1,
                    "scenario_id": scenario.scenario_id,
                    "seed": args.seed + episode,
                    **metrics,
                }
            )
            if (episode + 1) % 10 == 0 or episode + 1 == args.episodes:
                print(
                    f"{model_name}: episode {episode + 1}/{args.episodes}, "
                    f"scenario {scenario.scenario_id}, "
                    f"reward {metrics['episode_reward']:.3f}"
                )

    trainer.save_checkpoint(checkpoint_path)
    return checkpoint_path, history_path


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if args.max_agents < 2:
        raise ValueError("max-agents must be at least 2")
    if args.queue_capacity <= 0:
        raise ValueError("queue-capacity must be positive")
    if not 0.0 <= args.loss_probability <= 1.0:
        raise ValueError("loss-probability must be between 0 and 1")
    if not math.isfinite(args.distance_progress_reward) or (
        args.distance_progress_reward < 0
    ):
        raise ValueError("distance-progress-reward must be finite and non-negative")
    if not math.isfinite(args.visited_neighbor_penalty) or (
        args.visited_neighbor_penalty < 0
    ):
        raise ValueError("visited-neighbor-penalty must be finite and non-negative")

    scenarios = _read_training_scenarios(
        args.selection_csv,
        args.raw_data_dir,
        args.max_agents,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "training_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"training manifest already exists: {manifest_path}")
    manifest = {
        "training_split": "train",
        "scenario_ids": [scenario.scenario_id for scenario in scenarios],
        "episodes_per_model": args.episodes,
        "seed": args.seed,
        "max_agents": args.max_agents,
        "connectivity_range_m": args.connectivity_range_m,
        "queue_capacity": args.queue_capacity,
        "loss_probability": args.loss_probability,
        "distance_progress_reward": args.distance_progress_reward,
        "visited_neighbor_penalty": args.visited_neighbor_penalty,
        "message_count": 9,
        "message_interval_ms": 2_000,
        "deadline_duration_ms": 2_000,
        "ttl_hops": 10,
    }
    with manifest_path.open("x", encoding="utf-8") as destination:
        json.dump(manifest, destination, indent=2, allow_nan=False)
        destination.write("\n")

    print(f"Loaded {len(scenarios)} eligible training scenarios.")
    for model_name in ("ppo", "mappo"):
        checkpoint_path, history_path = _train_model(
            model_name,
            scenarios,
            args,
        )
        print(f"Saved {model_name} checkpoint to {checkpoint_path}")
        print(f"Saved {model_name} history to {history_path}")


if __name__ == "__main__":
    main()
