import numpy as np
import pytest

from nexgen.local_env import LocalRoutingEnv, RewardWeights
from nexgen.messages import MessageSchedule, ScheduledMessage
from nexgen.topology import Topology
from nexgen.waymo_adapter import VehicleRecord, WaymoFrame


def make_topology(
    positions: dict[str, tuple[float, float]],
    max_range: float = 1.1,
) -> Topology:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=max_range,
    )
    topology.apply_positions(0, positions)
    return topology


def make_routing_env(
    distance_progress: float = 0.0,
    loss_probability: float = 0.0,
    visited_neighbor_penalty: float = 0.0,
) -> LocalRoutingEnv:
    return LocalRoutingEnv(
        topology_factory=lambda: make_topology(
            {
                "car-a": (0.0, 0.0),
                "car-b": (1.0, 0.0),
                "car-c": (2.0, 0.0),
            }
        ),
        message_schedule=MessageSchedule(
            [ScheduledMessage(1, "car-a", "car-c", 0, 20, 2)]
        ),
        queue_capacity=2,
        per_hop_loss_probability=loss_probability,
        episode_duration_ms=20,
        max_agents=3,
        max_ttl_hops=2,
        reward_weights=RewardWeights(
            time_cost_per_pending_message=0.0,
            transmission_cost=0.0,
            distance_progress=distance_progress,
            visited_neighbor_penalty=visited_neighbor_penalty,
        ),
    )


def test_local_env_routes_with_neighbor_slots_and_shared_reward() -> None:
    env = make_routing_env()
    observation, info = env.reset(seed=7)

    assert info["agent_ids"] == ("car-a", "car-b", "car-c")
    assert observation["active_agents"].tolist() == [1, 0, 0]
    assert observation["action_mask"][0].tolist() == [1, 1, 0]
    assert np.all(observation["agent_features"] <= 1.0)
    assert np.all(observation["agent_features"] >= -1.0)

    observation, _, terminated, _, info = env.step(
        np.array([1, 0, 0], dtype=np.int64)
    )

    assert not terminated
    assert info["time_ms"] == 10
    assert observation["active_agents"].tolist() == [0, 1, 0]
    assert observation["action_mask"][1].tolist() == [1, 1, 1]
    assert info["neighbors_by_agent"] == {
        "car-b": ("car-a", "car-c"),
    }
    assert env.simulator.messages[1].previous_node == "car-a"
    assert env.simulator.messages[1].visited_nodes == {"car-a", "car-b"}
    assert observation["agent_features"][1, 15] == 1.0
    assert observation["agent_features"][1, 16] == 1.0
    assert observation["agent_features"][1, 22] == 0.0
    assert observation["agent_features"][1, 23] == 0.0

    observation, _, terminated, _, info = env.step(
        np.array([0, 2, 0], dtype=np.int64)
    )

    assert not terminated
    assert info["time_ms"] == 20
    assert observation["active_agents"].tolist() == [0, 0, 0]

    _, reward, terminated, truncated, info = env.step(
        np.zeros(3, dtype=np.int64)
    )

    assert terminated
    assert not truncated
    assert reward == 1.0
    assert info["metrics"]["delivered_count"] == 1
    assert info["metrics"]["data_transmission_attempts"] == 2
    result = env.get_result()
    assert result.topology_summary["snapshot_count"] == 3
    assert len(result.topology_history) == 3


def test_local_env_marks_non_previous_visited_neighbors() -> None:
    env = LocalRoutingEnv(
        topology_factory=lambda: make_topology(
            {
                "car-a": (0.0, 0.0),
                "car-b": (1.0, 0.0),
                "car-c": (2.0, 0.0),
                "car-d": (1.0, 1.0),
            }
        ),
        message_schedule=MessageSchedule(
            [ScheduledMessage(1, "car-a", "car-d", 0, 40, 4)]
        ),
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        episode_duration_ms=40,
        max_agents=4,
        max_ttl_hops=4,
    )
    observation, _ = env.reset(seed=7)
    observation, _, _, _, _ = env.step(
        np.array([1, 0, 0, 0], dtype=np.int64)
    )
    observation, _, _, _, _ = env.step(
        np.array([0, 2, 0, 0], dtype=np.int64)
    )
    observation, _, _, _, info = env.step(
        np.array([0, 0, 1, 0], dtype=np.int64)
    )

    assert info["neighbors_by_agent"]["car-b"] == (
        "car-a",
        "car-c",
        "car-d",
    )
    assert env.simulator.messages[1].previous_node == "car-c"
    assert env.simulator.messages[1].visited_nodes == {
        "car-a",
        "car-b",
        "car-c",
    }
    assert observation["agent_features"][1, 15] == 0.0
    assert observation["agent_features"][1, 16] == 1.0
    assert observation["agent_features"][1, 22] == 1.0
    assert observation["agent_features"][1, 23] == 1.0
    assert observation["agent_features"][1, 29] == 0.0
    assert observation["agent_features"][1, 30] == 0.0


def test_distance_progress_rewards_progress_and_penalizes_detours() -> None:
    env = make_routing_env(distance_progress=0.25)
    observation, _ = env.reset(seed=7)
    expected_progress = 0.25 / 1.1

    _, reward, _, _, info = env.step(
        np.array([1, 0, 0], dtype=np.int64)
    )

    assert reward == pytest.approx(expected_progress)
    assert info["reward_parts"]["distance_progress"] == pytest.approx(
        expected_progress
    )

    _, reward, _, _, info = env.step(
        np.array([0, 1, 0], dtype=np.int64)
    )

    assert reward == pytest.approx(-expected_progress)
    assert info["reward_parts"]["distance_progress"] == pytest.approx(
        -expected_progress
    )


def test_distance_progress_is_not_awarded_for_a_lost_transmission() -> None:
    env = make_routing_env(
        distance_progress=0.25,
        loss_probability=1.0,
    )
    env.reset(seed=7)

    _, reward, _, _, info = env.step(
        np.array([1, 0, 0], dtype=np.int64)
    )

    assert reward == -1.0
    assert info["reward_parts"]["distance_progress"] == 0.0


# Repeated hops cost reward, but the action remains available.
def test_visited_neighbor_penalty_applies_to_revisited_hops() -> None:
    env = make_routing_env(visited_neighbor_penalty=0.25)
    env.reset(seed=7)

    _, reward, _, _, info = env.step(
        np.array([1, 0, 0], dtype=np.int64)
    )

    assert reward == 0.0
    assert info["reward_parts"]["visited_neighbor_penalty"] == 0.0

    _, reward, _, _, info = env.step(
        np.array([0, 1, 0], dtype=np.int64)
    )

    assert reward == -0.25
    assert info["reward_parts"]["visited_neighbor_penalty"] == -0.25


def test_visited_neighbor_penalty_defaults_to_zero() -> None:
    env = make_routing_env()
    env.reset(seed=7)

    _, reward, _, _, info = env.step(
        np.array([1, 0, 0], dtype=np.int64)
    )

    assert reward == 0.0
    assert info["reward_parts"]["visited_neighbor_penalty"] == 0.0


def test_local_env_rejects_an_unavailable_neighbor_action() -> None:
    env = make_routing_env()
    env.reset(seed=3)

    with pytest.raises(ValueError, match="no current neighbor"):
        env.step(np.array([2, 0, 0], dtype=np.int64))

    observation, _, _, _, _ = env.step(
        np.array([1, 0, 0], dtype=np.int64)
    )
    assert observation["active_agents"].tolist() == [0, 1, 0]


def test_local_env_applies_waymo_frames_before_the_next_decision() -> None:
    frames = (
        WaymoFrame(
            "scene",
            100.0,
            0,
            (
                VehicleRecord("car-a", 0.0, 0.0),
                VehicleRecord("car-b", 1.0, 0.0),
            ),
        ),
        WaymoFrame(
            "scene",
            100.01,
            10,
            (
                VehicleRecord("car-a", 0.0, 0.0),
                VehicleRecord("car-b", 2.0, 0.0),
            ),
        ),
    )
    env = LocalRoutingEnv(
        topology_factory=lambda: Topology(
            _nodes={},
            _edges={},
            _distances={},
            _max_connectivity_range=1.1,
        ),
        message_schedule=MessageSchedule(()),
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        episode_duration_ms=10,
        frames=frames,
        max_agents=2,
    )

    env.reset(seed=1)
    env.step(np.zeros(2, dtype=np.int64))

    assert env.current_time_ms == 10
    assert not env.simulator.topology.has_edge("car-a", "car-b")


def test_local_env_applies_off_tick_frames_at_the_next_network_tick() -> None:
    # Both snapshots fall between ticks and must be applied in timestamp order.
    frames = (
        WaymoFrame(
            "scene",
            100.0,
            0,
            (
                VehicleRecord("car-a", 0.0, 0.0),
                VehicleRecord("car-b", 3.0, 0.0),
            ),
        ),
        WaymoFrame(
            "scene",
            100.015,
            15,
            (
                VehicleRecord("car-a", 0.0, 0.0),
                VehicleRecord("car-b", 0.5, 0.0),
            ),
        ),
        WaymoFrame(
            "scene",
            100.016,
            16,
            (
                VehicleRecord("car-a", 0.0, 0.0),
                VehicleRecord("car-b", 2.0, 0.0),
            ),
        ),
    )
    env = LocalRoutingEnv(
        topology_factory=lambda: Topology(
            _nodes={},
            _edges={},
            _distances={},
            _max_connectivity_range=1.1,
        ),
        message_schedule=MessageSchedule(()),
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        episode_duration_ms=20,
        frames=frames,
        max_agents=2,
    )

    env.reset(seed=1)
    env.step(np.zeros(2, dtype=np.int64))

    assert env.current_time_ms == 10
    assert not env.simulator.topology.has_edge("car-a", "car-b")

    env.step(np.zeros(2, dtype=np.int64))

    assert env.current_time_ms == 20
    assert not env.simulator.topology.has_edge("car-a", "car-b")
