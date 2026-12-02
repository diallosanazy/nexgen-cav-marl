"""Matched evaluation helpers for shared local routing policies."""

import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from math import hypot
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from nexgen.aodv import AODVRouter
from nexgen.local_env import LocalObservation, LocalRoutingEnv
from nexgen.policies._ppo_core import PPOTrainer
from nexgen.routing import (
    gpsr_greedy_only_actions,
    shortest_path_actions,
)
from nexgen.sim import MessageSimulator, SimulationResult
from nexgen.messages import MessageSchedule, ScheduledMessage
from nexgen.waymo import Scenario, read_scenarios
from nexgen.waymo_adapter import WaymoFrame, scenario_to_frames

ActionProvider = Callable[
    [
        LocalRoutingEnv,
        LocalObservation,
        Mapping[str, object],
    ],
    NDArray[np.int64],
]
PolicyFactory = Callable[[], ActionProvider]
EnvironmentFactory = Callable[[], LocalRoutingEnv]


@dataclass(frozen=True, slots=True)
class EvaluationRun:
    method: str
    seed: int
    result: SimulationResult


def load_waymo_scenario_frames(
    shard_path: str | Path,
    scenario_id: str,
    track_ids: Sequence[str] | None = None,
    max_track_count: int | None = None,
) -> tuple[tuple[WaymoFrame, ...], tuple[str, ...]]:
    shard = Path(shard_path)
    for _, scenario in read_scenarios([shard]):
        if scenario.scenario_id == scenario_id:
            return filter_scenario_frames(
                scenario,
                track_ids,
                max_track_count,
            )
    raise ValueError(f"scenario {scenario_id} was not found in {shard}")


def filter_scenario_frames(
    scenario: Scenario,
    track_ids: Sequence[str] | None = None,
    max_track_count: int | None = None,
) -> tuple[tuple[WaymoFrame, ...], tuple[str, ...]]:
    frames = scenario_to_frames(scenario)
    if max_track_count is not None and max_track_count <= 0:
        raise ValueError("max_track_count must be positive")
    complete_track_ids = {
        str(track.track_id)
        for track in scenario.vehicles
        if len(track.states) == len(scenario.timestamps)
        and all(state.has_position for state in track.states)
    }

    if track_ids is None:
        selected_track_ids = tuple(sorted(complete_track_ids))
        if max_track_count is not None:
            selected_track_ids = selected_track_ids[:max_track_count]
    else:
        requested_track_ids = tuple(
            str(track_id).strip() for track_id in track_ids
        )
        if not requested_track_ids or any(
            not track_id for track_id in requested_track_ids
        ):
            raise ValueError("at least one non-empty track ID is required")
        if len(requested_track_ids) != len(set(requested_track_ids)):
            raise ValueError("track IDs must be unique")
        selected_track_ids = tuple(sorted(requested_track_ids))
        if (
            max_track_count is not None
            and len(selected_track_ids) > max_track_count
        ):
            raise ValueError(
                "selected tracks exceed max_track_count"
            )

    unavailable_track_ids = set(selected_track_ids) - complete_track_ids
    if unavailable_track_ids:
        raise ValueError(
            "selected tracks must have a valid position in every frame: "
            + ", ".join(sorted(unavailable_track_ids))
        )
    if not selected_track_ids:
        raise ValueError(
            "scenario has no tracks with valid positions in every frame"
        )

    selected_set = set(selected_track_ids)
    filtered_frames = tuple(
        replace(
            frame,
            vehicles=tuple(
                vehicle
                for vehicle in frame.vehicles
                if vehicle.track_id in selected_set
            ),
        )
        for frame in frames
    )
    return filtered_frames, selected_track_ids


def make_scenario_message_schedule(
    frames: Sequence[WaymoFrame],
    track_ids: Sequence[str],
    *,
    message_count: int = 9,
    interval_ms: int = 2_000,
    deadline_duration_ms: int = 2_000,
    ttl_hops: int = 10,
) -> MessageSchedule:
    """Build a reproducible schedule from the scenario's first frame."""
    if not frames:
        raise ValueError("scenario frames are required")
    if message_count <= 0 or interval_ms <= 0:
        raise ValueError("message_count and interval_ms must be positive")
    if deadline_duration_ms <= 0 or ttl_hops <= 0:
        raise ValueError("deadline duration and TTL must be positive")

    selected_track_ids = tuple(sorted(str(track_id) for track_id in track_ids))
    if len(selected_track_ids) != len(set(selected_track_ids)):
        raise ValueError("track IDs must be unique")
    if len(selected_track_ids) < message_count * 2:
        raise ValueError(
            "at least two distinct tracks per scheduled message are required"
        )

    positions = {
        vehicle.track_id: (vehicle.x_m, vehicle.y_m)
        for vehicle in frames[0].vehicles
    }
    missing_track_ids = set(selected_track_ids) - positions.keys()
    if missing_track_ids:
        raise ValueError(
            "selected tracks must appear in the first frame: "
            + ", ".join(sorted(missing_track_ids))
        )

    remaining = list(selected_track_ids)
    pairs: list[tuple[str, str]] = []
    # Reserve both endpoints after each choice so messages use distinct vehicles.
    for _ in range(message_count):
        candidates = sorted(
            (
                -hypot(
                    positions[first_id][0] - positions[second_id][0],
                    positions[first_id][1] - positions[second_id][1],
                ),
                first_id,
                second_id,
            )
            for first_id, second_id in combinations(remaining, 2)
        )
        _, source, destination = candidates[0]
        pairs.append((source, destination))
        remaining.remove(source)
        remaining.remove(destination)

    messages = tuple(
        ScheduledMessage(
            message_id=message_id,
            source=source,
            destination=destination,
            created_at_ms=message_id * interval_ms,
            deadline_ms=message_id * interval_ms + deadline_duration_ms,
            ttl_hops=ttl_hops,
        )
        for message_id, (source, destination) in enumerate(pairs)
    )
    if messages[-1].deadline_ms > frames[-1].sim_time_ms:
        raise ValueError("message schedule extends beyond the scenario")
    return MessageSchedule(messages)


def read_message_schedule_csv(path: str | Path) -> MessageSchedule:
    schedule_path = Path(path)
    required_fields = (
        "message_id",
        "source",
        "destination",
        "created_at_ms",
        "deadline_ms",
        "ttl_hops",
    )
    messages: list[ScheduledMessage] = []
    with schedule_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"{schedule_path}: CSV file has no header")
        missing_fields = set(required_fields) - set(reader.fieldnames)
        if missing_fields:
            raise ValueError(
                f"{schedule_path}: missing columns "
                + ", ".join(sorted(missing_fields))
            )

        for row_number, row in enumerate(reader, start=2):
            values: dict[str, str] = {}
            for field in required_fields:
                value = row.get(field)
                if value is None or not value.strip():
                    raise ValueError(
                        f"{schedule_path}: row {row_number} has an empty "
                        "required value"
                    )
                values[field] = value.strip()
            try:
                messages.append(
                    ScheduledMessage(
                        message_id=int(values["message_id"]),
                        source=values["source"],
                        destination=values["destination"],
                        created_at_ms=int(values["created_at_ms"]),
                        deadline_ms=int(values["deadline_ms"]),
                        ttl_hops=int(values["ttl_hops"]),
                    )
                )
            except ValueError as error:
                raise ValueError(
                    f"{schedule_path}: invalid message on row "
                    f"{row_number}: {error}"
                ) from error

    if not messages:
        raise ValueError(
            f"{schedule_path}: schedule must contain at least one message"
        )
    return MessageSchedule(messages)


def learned_policy_factory(
    trainer: PPOTrainer,
) -> PolicyFactory:
    def provide_actions(
        _env: LocalRoutingEnv,
        observation: LocalObservation,
        _info: Mapping[str, object],
    ) -> NDArray[np.int64]:
        return trainer.act(observation, deterministic=True)

    # Deterministic actions keep policy sampling out of the matched seed effects.
    return lambda: provide_actions


def shortest_path_policy_factory() -> PolicyFactory:
    return _route_policy_factory(
        lambda simulator: shortest_path_actions(
            simulator.topology,
            simulator.queues,
            simulator.messages,
        )
    )


def gpsr_greedy_only_policy_factory() -> PolicyFactory:
    return _route_policy_factory(
        lambda simulator: gpsr_greedy_only_actions(
            simulator.topology,
            simulator.queues,
            simulator.messages,
        )
    )


def aodv_policy_factory(
    route_lifetime_ms: int = 3_000,
    request_timeout_ms: int = 1_000,
) -> PolicyFactory:
    def create_provider() -> ActionProvider:
        router = AODVRouter(
            route_lifetime_ms=route_lifetime_ms,
            request_timeout_ms=request_timeout_ms,
        )

        def provide_actions(
            env: LocalRoutingEnv,
            _observation: LocalObservation,
            info: Mapping[str, object],
        ) -> NDArray[np.int64]:
            simulator = _get_simulator(env)
            routes = router.actions(env.current_time_ms, simulator)
            return _routes_to_action_indices(env, info, routes)

        return provide_actions

    return create_provider


def run_matched_evaluations(
    environment_factory: EnvironmentFactory,
    policy_factories: Mapping[str, PolicyFactory],
    seeds: Sequence[int],
) -> tuple[EvaluationRun, ...]:
    if not policy_factories:
        raise ValueError("at least one policy is required")
    if not seeds:
        raise ValueError("at least one evaluation seed is required")
    if any(seed < 0 for seed in seeds):
        raise ValueError("evaluation seeds must be non-negative")

    runs: list[EvaluationRun] = []
    # Give every method and seed a fresh environment and policy instance.
    for seed in seeds:
        for method in sorted(policy_factories):
            env = environment_factory()
            provider = policy_factories[method]()
            observation, info = env.reset(seed=seed)
            done = False
            while not done:
                actions = provider(env, observation, info)
                observation, _, terminated, truncated, info = env.step(actions)
                done = terminated or truncated
            runs.append(
                EvaluationRun(
                    method=method,
                    seed=seed,
                    result=env.get_result(),
                )
            )
            env.close()
    return tuple(runs)


def _route_policy_factory(
    select_routes: Callable[[MessageSimulator], Mapping[str, str | None]],
) -> PolicyFactory:
    def provide_actions(
        env: LocalRoutingEnv,
        _observation: LocalObservation,
        info: Mapping[str, object],
    ) -> NDArray[np.int64]:
        return _routes_to_action_indices(
            env,
            info,
            select_routes(_get_simulator(env)),
        )

    return lambda: provide_actions


def _get_simulator(env: LocalRoutingEnv) -> MessageSimulator:
    if env.simulator is None:
        raise RuntimeError("reset must be called before selecting a route")
    return env.simulator


def _routes_to_action_indices(
    env: LocalRoutingEnv,
    info: Mapping[str, object],
    routes: Mapping[str, str | None],
) -> NDArray[np.int64]:
    agent_ids = info.get("agent_ids")
    neighbors_by_agent = info.get("neighbors_by_agent")
    if not isinstance(agent_ids, tuple) or not isinstance(
        neighbors_by_agent,
        dict,
    ):
        raise ValueError("environment info is missing local agent data")

    actions = np.zeros(env.max_agents, dtype=np.int64)
    agent_indices = {
        agent_id: index for index, agent_id in enumerate(agent_ids)
    }
    for source, destination in routes.items():
        if destination is None:
            continue
        if source not in agent_indices:
            raise ValueError(f"unknown routing agent {source}")
        neighbors = neighbors_by_agent.get(source)
        if not isinstance(neighbors, tuple) or destination not in neighbors:
            raise ValueError(
                f"{source} selected a device outside its current neighbors"
            )
        actions[agent_indices[source]] = neighbors.index(destination) + 1
    return actions
