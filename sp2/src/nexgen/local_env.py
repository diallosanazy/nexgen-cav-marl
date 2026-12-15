"""Local-observation environment for shared vehicle-routing policies."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, TypedDict

import gymnasium
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from nexgen.messages import (
    Message,
    MessageEventType,
    MessageSchedule,
    MessageStatus,
)
from nexgen.sim import (
    NETWORK_STEP_MS,
    MessageSimulator,
    SimulationResult,
    TopologyHistoryRecorder,
    apply_waymo_frame,
)
from nexgen.topology import Topology
from nexgen.waymo_adapter import WaymoFrame

WAIT_ACTION = 0
_SELF_FEATURES = 10
_NEIGHBOR_FEATURES = 7


class LocalObservation(TypedDict):
    agent_features: NDArray[np.float32]
    active_agents: NDArray[np.int8]
    action_mask: NDArray[np.int8]


@dataclass(frozen=True, slots=True)
class RewardWeights:
    on_time_delivery: float = 1.0
    late_delivery: float = 0.25
    drop_penalty: float = 1.0
    time_cost_per_pending_message: float = 0.001
    transmission_cost: float = 0.01
    distance_progress: float = 0.0
    visited_neighbor_penalty: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.on_time_delivery,
            self.late_delivery,
            self.drop_penalty,
            self.time_cost_per_pending_message,
            self.transmission_cost,
            self.distance_progress,
            self.visited_neighbor_penalty,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("reward weights must be finite")
        if any(value < 0 for value in values):
            raise ValueError("reward weights must be non-negative")


class LocalRoutingEnv(
    gymnasium.Env[LocalObservation, NDArray[np.int64]]
):
    """Run one network episode with a shared local policy for all vehicles."""

    metadata: dict[str, list[str]] = {"render_modes": []}

    def __init__(
        self,
        topology_factory: Callable[[], Topology],
        message_schedule: MessageSchedule,
        queue_capacity: int,
        per_hop_loss_probability: float,
        episode_duration_ms: int | None = None,
        frames: Sequence[WaymoFrame] = (),
        max_agents: int = 50,
        max_ttl_hops: int = 10,
        max_deadline_ms: int = 20_000,
        hop_delay_steps: int = 1,
        reward_weights: RewardWeights = RewardWeights(),
    ) -> None:
        super().__init__()
        if max_agents <= 0:
            raise ValueError("max_agents must be positive")
        if max_ttl_hops <= 0:
            raise ValueError("max_ttl_hops must be positive")
        if max_deadline_ms <= 0:
            raise ValueError("max_deadline_ms must be positive")
        if episode_duration_ms is None and not frames:
            raise ValueError(
                "episode_duration_ms is required when no frames are provided"
            )
        if episode_duration_ms is not None and (
            episode_duration_ms < 0
            or episode_duration_ms % NETWORK_STEP_MS
        ):
            raise ValueError(
                f"episode_duration_ms must be a non-negative multiple of "
                f"{NETWORK_STEP_MS}"
            )

        self._topology_factory = topology_factory
        self._configured_schedule = message_schedule
        self._configured_frames = tuple(frames)
        self._configured_duration_ms = episode_duration_ms
        self.queue_capacity = queue_capacity
        self.per_hop_loss_probability = per_hop_loss_probability
        self.max_agents = max_agents
        self.max_neighbors = max_agents - 1
        self.max_ttl_hops = max_ttl_hops
        self.max_deadline_ms = max_deadline_ms
        self.hop_delay_steps = hop_delay_steps
        self.reward_weights = reward_weights
        self._action_count = max_agents
        self._feature_count = (
            _SELF_FEATURES + self.max_neighbors * _NEIGHBOR_FEATURES
        )
        self.action_space = spaces.MultiDiscrete(
            np.full(max_agents, self._action_count, dtype=np.int64)
        )
        self.observation_space = spaces.Dict(
            {
                "agent_features": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(max_agents, self._feature_count),
                    dtype=np.float32,
                ),
                "active_agents": spaces.MultiBinary(max_agents),
                "action_mask": spaces.MultiBinary(
                    (max_agents, self._action_count)
                ),
            }
        )
        self.simulator: MessageSimulator | None = None
        self._frames: tuple[WaymoFrame, ...] = ()
        self._schedule = message_schedule
        self._episode_duration_ms = 0
        self._next_frame_index = 0
        self._time_ms = 0
        self._agent_ids: tuple[str, ...] = ()
        self._neighbors_by_agent: dict[str, tuple[str, ...]] = {}
        self._active_agent_ids: set[str] = set()
        self._reward_event_index = 0
        self._topology_history: TopologyHistoryRecorder | None = None
        self._has_reset = False
        self._finished = False

    @property
    def agent_ids(self) -> tuple[str, ...]:
        return self._agent_ids

    @property
    def current_time_ms(self) -> int:
        return self._time_ms

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[LocalObservation, dict[str, object]]:
        super().reset(seed=seed)
        selected_options = options or {}
        self._frames = tuple(
            selected_options.get("frames", self._configured_frames)
        )
        self._schedule = selected_options.get(
            "message_schedule",
            self._configured_schedule,
        )
        if not isinstance(self._schedule, MessageSchedule):
            raise TypeError("message_schedule must be a MessageSchedule")
        self._validate_frames(self._frames)
        if self._configured_duration_ms is None and not self._frames:
            raise ValueError(
                "frames are required when episode_duration_ms is not set"
            )
        self._episode_duration_ms = self._get_episode_duration()
        if self._frames and (
            self._frames[-1].sim_time_ms > self._episode_duration_ms
        ):
            raise ValueError("episode duration cannot end before the last frame")
        if any(
            message.created_at_ms > self._episode_duration_ms
            for message in self._schedule.messages
        ):
            raise ValueError("scheduled messages cannot start after the episode")

        topology = self._topology_factory()
        if self._frames and not apply_waymo_frame(topology, self._frames[0]):
            raise RuntimeError("could not apply the first Waymo frame")
        self._topology_history = TopologyHistoryRecorder()
        self._topology_history.record(0, topology)
        self._next_frame_index = 1 if self._frames else 0
        node_ids = set(topology.get_edges())
        if len(node_ids) > self.max_agents:
            raise ValueError(
                f"topology has {len(node_ids)} devices, above max_agents "
                f"{self.max_agents}"
            )
        for message in self._schedule.messages:
            if (
                message.source not in node_ids
                or message.destination not in node_ids
            ):
                raise ValueError(
                    f"message {message.message_id} uses an unknown device"
                )

        channel_seed = (
            seed
            if seed is not None
            else int(self.np_random.integers(0, 2**31))
        )
        self.simulator = MessageSimulator(
            topology,
            queue_capacity=self.queue_capacity,
            per_hop_loss_probability=self.per_hop_loss_probability,
            random_seed=channel_seed,
            hop_delay_steps=self.hop_delay_steps,
            message_schedule=self._schedule,
        )
        self._time_ms = 0
        self._reward_event_index = 0
        self._finished = False
        self._has_reset = True
        self.simulator.prepare_step(0)
        observation, neighbors = self._build_observation()
        return observation, self._build_info(observation, neighbors)

    def step(
        self,
        actions: NDArray[np.int64],
    ) -> tuple[
        LocalObservation,
        float,
        bool,
        bool,
        dict[str, object],
    ]:
        if not self._has_reset or self.simulator is None:
            raise RuntimeError("reset must be called before step")
        if self._finished:
            raise RuntimeError("the episode is already finished")

        selected_actions = np.asarray(actions)
        if selected_actions.shape != (self.max_agents,):
            raise ValueError(
                f"actions must have shape ({self.max_agents},)"
            )
        if not np.issubdtype(selected_actions.dtype, np.integer):
            raise TypeError("actions must contain integer choices")

        action_map: dict[str, str | None] = {}
        for index, agent_id in enumerate(self._agent_ids):
            action = int(selected_actions[index])
            if not 0 <= action < self._action_count:
                raise ValueError(f"{agent_id}: action is outside the action space")
            if action == WAIT_ACTION:
                continue
            if agent_id not in self._active_agent_ids:
                raise ValueError(f"{agent_id}: no queued message to route")
            neighbors = self._neighbors_by_agent[agent_id]
            neighbor_index = action - 1
            if neighbor_index >= len(neighbors):
                raise ValueError(f"{agent_id}: action selects no current neighbor")
            action_map[agent_id] = neighbors[neighbor_index]

        previous_data_attempts = self.simulator.transmission_attempts
        previous_control_attempts = self.simulator.control_transmission_attempts
        self.simulator.step(self._time_ms, action_map)
        reward, reward_parts = self._get_reward(
            previous_data_attempts,
            previous_control_attempts,
        )

        terminated = self._time_ms >= self._episode_duration_ms
        if terminated:
            self._finished = True
        else:
            self._time_ms += NETWORK_STEP_MS
            self._apply_frame_at_current_time()
            if self._topology_history is None:
                raise RuntimeError("reset must be called before recording topology")
            self._topology_history.record(
                self._time_ms,
                self.simulator.topology,
            )
            self.simulator.prepare_step(self._time_ms)

        observation, neighbors = self._build_observation()
        info = self._build_info(observation, neighbors)
        info["reward_parts"] = reward_parts
        info["metrics"] = self.simulator.get_metrics(self._time_ms)
        return observation, reward, terminated, False, info

    def get_result(self) -> SimulationResult:
        if self.simulator is None or self._topology_history is None:
            raise RuntimeError("reset must be called before getting a result")
        return self.simulator.get_result(
            self._time_ms,
            self._topology_history.snapshots,
        )

    def _get_episode_duration(self) -> int:
        if self._configured_duration_ms is not None:
            return self._configured_duration_ms
        return self._frames[-1].sim_time_ms

    @staticmethod
    def _validate_frames(frames: Sequence[WaymoFrame]) -> None:
        if not frames:
            return
        if frames[0].sim_time_ms != 0:
            raise ValueError("the first frame must start at 0 ms")
        last_time_ms = -1
        for frame in frames:
            if frame.sim_time_ms <= last_time_ms:
                raise ValueError("frame times must be strictly increasing")
            last_time_ms = frame.sim_time_ms

    def _apply_frame_at_current_time(self) -> None:
        if self.simulator is None:
            raise RuntimeError("reset must be called before advancing frames")
        # Snapshots between network ticks wait until their timestamp is due.
        while self._next_frame_index < len(self._frames):
            frame = self._frames[self._next_frame_index]
            if frame.sim_time_ms > self._time_ms:
                return
            if not apply_waymo_frame(self.simulator.topology, frame):
                raise RuntimeError(
                    f"could not apply Waymo frame at {frame.sim_time_ms} ms"
                )
            self._next_frame_index += 1

    def _build_observation(
        self,
    ) -> tuple[LocalObservation, dict[str, tuple[str, ...]]]:
        if self.simulator is None:
            raise RuntimeError("reset must be called before observing")
        topology = self.simulator.topology
        edges = topology.get_edges()
        self._agent_ids = tuple(sorted(edges))
        if len(self._agent_ids) > self.max_agents:
            raise ValueError("topology has more devices than max_agents")

        features = np.zeros(
            (self.max_agents, self._feature_count),
            dtype=np.float32,
        )
        active = np.zeros(self.max_agents, dtype=np.int8)
        action_mask = np.zeros(
            (self.max_agents, self._action_count),
            dtype=np.int8,
        )
        action_mask[:, WAIT_ACTION] = 1
        neighbors_by_agent: dict[str, tuple[str, ...]] = {}
        self._active_agent_ids = set()

        for agent_index, agent_id in enumerate(self._agent_ids):
            queue = self.simulator.queues[agent_id]
            if not queue:
                continue
            message = self.simulator.messages[queue[0]]
            if message.status is not MessageStatus.PENDING:
                raise RuntimeError(
                    f"message {message.message_id} is not pending"
                )
            neighbors = tuple(sorted(edges[agent_id]))
            if len(neighbors) > self.max_neighbors:
                raise ValueError(
                    f"{agent_id} has more neighbors than max_agents allows"
                )
            self._active_agent_ids.add(agent_id)
            neighbors_by_agent[agent_id] = neighbors
            active[agent_index] = 1
            action_mask[agent_index, 1 : len(neighbors) + 1] = 1
            features[agent_index] = self._local_features(
                agent_id,
                message,
                len(queue),
                neighbors,
            )

        self._neighbors_by_agent = neighbors_by_agent
        observation: LocalObservation = {
            "agent_features": features,
            "active_agents": active,
            "action_mask": action_mask,
        }
        return observation, neighbors_by_agent

    def _local_features(
        self,
        agent_id: str,
        message: Message,
        queue_length: int,
        neighbors: tuple[str, ...],
    ) -> NDArray[np.float32]:
        if self.simulator is None:
            raise RuntimeError("reset must be called before observing")
        topology = self.simulator.topology
        position = topology.get_node(agent_id).get_position
        destination_position = topology.get_node(
            message.destination
        ).get_position
        distance_scale = topology.max_connectivity_range
        if distance_scale > 0:
            destination_dx = (
                destination_position[0] - position[0]
            ) / distance_scale
            destination_dy = (
                destination_position[1] - position[1]
            ) / distance_scale
        else:
            destination_dx = 0.0
            destination_dy = 0.0

        features = np.zeros(self._feature_count, dtype=np.float32)
        max_queue = max(1, self.queue_capacity)
        max_deadline_ms = self.max_deadline_ms
        features[:_SELF_FEATURES] = (
            queue_length / max_queue,
            message.ttl_hops / self.max_ttl_hops,
            max(0, message.deadline_ms - self._time_ms) / max_deadline_ms,
            max(0, self._time_ms - message.created_at_ms) / max_deadline_ms,
            np.clip(destination_dx, -1.0, 1.0),
            np.clip(destination_dy, -1.0, 1.0),
            (
                min(
                    math.dist(position, destination_position) / distance_scale,
                    1.0,
                )
                if distance_scale > 0
                else 0.0
            ),
            message.hop_count / self.max_ttl_hops,
            (
                len(neighbors) / self.max_neighbors
                if self.max_neighbors
                else 0.0
            ),
            (
                self._time_ms / self._episode_duration_ms
                if self._episode_duration_ms
                else 0.0
            ),
        )
        for neighbor_index, neighbor_id in enumerate(neighbors):
            neighbor_position = topology.get_node(neighbor_id).get_position
            offset = _SELF_FEATURES + neighbor_index * _NEIGHBOR_FEATURES
            if distance_scale > 0:
                relative_x = (
                    neighbor_position[0] - position[0]
                ) / distance_scale
                relative_y = (
                    neighbor_position[1] - position[1]
                ) / distance_scale
                neighbor_destination_distance = min(
                    math.dist(neighbor_position, destination_position)
                    / distance_scale,
                    1.0,
                )
            else:
                relative_x = 0.0
                relative_y = 0.0
                neighbor_destination_distance = 0.0
            features[offset : offset + _NEIGHBOR_FEATURES] = (
                np.clip(relative_x, -1.0, 1.0),
                np.clip(relative_y, -1.0, 1.0),
                neighbor_destination_distance,
                len(self.simulator.queues[neighbor_id]) / max_queue,
                1.0 - self.per_hop_loss_probability,
                float(neighbor_id == message.previous_node),
                float(neighbor_id in message.visited_nodes),
            )

        return np.clip(features, -1.0, 1.0)

    def _build_info(
        self,
        observation: LocalObservation,
        neighbors_by_agent: Mapping[str, tuple[str, ...]],
    ) -> dict[str, object]:
        return {
            "time_ms": self._time_ms,
            "agent_ids": self._agent_ids,
            "neighbors_by_agent": dict(neighbors_by_agent),
            "global_state": self._global_state(observation),
        }

    def _global_state(
        self,
        observation: LocalObservation,
    ) -> NDArray[np.float32]:
        if self.simulator is None:
            raise RuntimeError("reset must be called before reading state")
        adjacency = np.zeros(
            (self.max_agents, self.max_agents),
            dtype=np.float32,
        )
        index_by_agent = {
            agent_id: index for index, agent_id in enumerate(self._agent_ids)
        }
        for agent_id, neighbors in self.simulator.topology.get_edges().items():
            source_index = index_by_agent[agent_id]
            for neighbor_id in neighbors:
                adjacency[source_index, index_by_agent[neighbor_id]] = 1.0

        in_flight = np.zeros((self.max_agents, 2), dtype=np.float32)
        max_delay_ms = max(
            NETWORK_STEP_MS,
            self.hop_delay_steps * NETWORK_STEP_MS,
        )
        for transmission in self.simulator.in_flight.values():
            message = self.simulator.messages[transmission.message_id]
            source_index = index_by_agent[message.current_node]
            in_flight[source_index, 0] += 1.0
            in_flight[source_index, 1] += (
                max(0, transmission.arrival_time_ms - self._time_ms)
                / max_delay_ms
            )
        in_flight[:, 0] /= self.max_agents
        in_flight[:, 1] /= self.max_agents
        return np.concatenate(
            (
                observation["agent_features"].reshape(-1),
                observation["active_agents"].astype(np.float32),
                adjacency.reshape(-1),
                in_flight.reshape(-1),
                np.array(
                    [
                        self._time_ms / self._episode_duration_ms
                        if self._episode_duration_ms
                        else 0.0
                    ],
                    dtype=np.float32,
                ),
            )
        ).astype(np.float32)

    def _get_reward(
        self,
        previous_data_attempts: int,
        previous_control_attempts: int,
    ) -> tuple[float, dict[str, float]]:
        if self.simulator is None:
            raise RuntimeError("reset must be called before calculating reward")
        weights = self.reward_weights
        reward_parts = {
            "on_time_delivery": 0.0,
            "late_delivery": 0.0,
            "drop_penalty": 0.0,
            "time_cost": 0.0,
            "transmission_cost": 0.0,
            "distance_progress": 0.0,
            "visited_neighbor_penalty": 0.0,
        }
        # Delivery and drop rewards are event-based; waiting costs apply every tick.
        new_events = self.simulator.history.events[self._reward_event_index :]
        for event in new_events:
            if event.event_type is MessageEventType.DELIVERED:
                message = self.simulator.messages[event.message_id]
                if message.deadline_missed:
                    reward_parts["late_delivery"] += weights.late_delivery
                else:
                    reward_parts["on_time_delivery"] += weights.on_time_delivery
            elif event.event_type in (
                MessageEventType.DROPPED,
                MessageEventType.EXPIRED,
            ):
                reward_parts["drop_penalty"] -= weights.drop_penalty
            elif event.event_type is MessageEventType.TRANSMISSION_ATTEMPT:
                if (
                    weights.distance_progress > 0.0
                    or weights.visited_neighbor_penalty > 0.0
                ):
                    if event.node_id is None or event.peer_id is None:
                        raise RuntimeError(
                            "transmission attempt is missing its source or neighbor"
                        )
                    message = self.simulator.messages[event.message_id]
                    # This discourages loops, but the action stays available.
                    if (
                        weights.visited_neighbor_penalty > 0.0
                        and event.peer_id in message.visited_nodes
                    ):
                        reward_parts["visited_neighbor_penalty"] -= (
                            weights.visited_neighbor_penalty
                        )
                    if (
                        weights.distance_progress > 0.0
                        and event.message_id in self.simulator.in_flight
                    ):
                        topology = self.simulator.topology
                        destination_position = topology.get_node(
                            message.destination
                        ).get_position
                        source_position = topology.get_node(
                            event.node_id
                        ).get_position
                        neighbor_position = topology.get_node(
                            event.peer_id
                        ).get_position
                        distance_scale = max(topology.max_connectivity_range, 1.0)
                        normalized_progress = float(
                            np.clip(
                                (
                                    math.dist(source_position, destination_position)
                                    - math.dist(neighbor_position, destination_position)
                                )
                                / distance_scale,
                                -1.0,
                                1.0,
                            )
                        )
                        reward_parts["distance_progress"] += (
                            weights.distance_progress * normalized_progress
                        )
        self._reward_event_index = len(self.simulator.history.events)

        pending_count = sum(
            message.status is MessageStatus.PENDING
            for message in self.simulator.messages.values()
        )
        reward_parts["time_cost"] = (
            -weights.time_cost_per_pending_message * pending_count
        )
        attempts = (
            self.simulator.transmission_attempts
            - previous_data_attempts
            + self.simulator.control_transmission_attempts
            - previous_control_attempts
        )
        reward_parts["transmission_cost"] = (
            -weights.transmission_cost * attempts
        )
        return sum(reward_parts.values()), reward_parts
