from collections import deque

import pytest

from nexgen.messages import Message, MessageStatus
from nexgen.routing import (
    gpsr_greedy_only_actions,
    gpsr_greedy_only_next_hop,
    shortest_path_actions,
    shortest_path_next_hop,
)
from nexgen.sim import MessageSimulator
from nexgen.topology import Topology


# These tests check that the shortest-path method picks a current neighbor.
def make_topology(
    positions: dict[str, tuple[float, float]],
    max_range: float,
) -> Topology:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=max_range,
    )
    topology.apply_positions(0, positions)
    return topology


def test_shortest_path_chooses_a_deterministic_first_hop() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (0.0, 1.0),
            "car-d": (1.0, 1.0),
        },
        max_range=1.1,
    )

    assert shortest_path_next_hop(topology, "car-a", "car-d") == "car-b"


def test_shortest_path_waits_when_destination_is_disconnected() -> None:
    topology = make_topology(
        {"car-a": (0.0, 0.0), "car-b": (10.0, 0.0)},
        max_range=1.0,
    )

    assert shortest_path_next_hop(topology, "car-a", "car-b") is None


def test_shortest_path_rejects_unknown_devices() -> None:
    topology = make_topology({"car-a": (0.0, 0.0)}, max_range=1.0)

    with pytest.raises(ValueError, match="unknown destination"):
        shortest_path_next_hop(topology, "car-a", "car-b")


def test_shortest_path_actions_uses_the_head_message() -> None:
    topology = make_topology(
        {"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)},
        max_range=1.0,
    )
    message = Message(
        message_id=1,
        source="car-a",
        destination="car-b",
        created_at_ms=0,
        deadline_ms=100,
        ttl_hops=2,
    )

    actions = shortest_path_actions(
        topology,
        {"car-a": deque([1, 2]), "car-b": deque()},
        {1: message},
    )

    assert actions == {"car-a": "car-b"}


def test_shortest_path_delivers_a_message_over_two_hops() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (0.0, 1.0),
            "car-d": (1.0, 1.0),
        },
        max_range=1.1,
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = Message(
        message_id=1,
        source="car-a",
        destination="car-d",
        created_at_ms=0,
        deadline_ms=100,
        ttl_hops=2,
    )
    simulator.add_message(message)

    for time_ms in (0, 10, 20):
        simulator.step(
            time_ms,
            lambda: shortest_path_actions(
                topology,
                simulator.queues,
                simulator.messages,
            ),
        )

    assert message.status is MessageStatus.DELIVERED
    assert message.delivered_at_ms == 20
    assert message.hop_count == 2


def test_gpsr_greedy_only_chooses_a_closer_neighbor() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (0.0, 1.0),
            "car-d": (2.0, 0.0),
        },
        max_range=1.1,
    )
    message = Message(
        message_id=1,
        source="car-a",
        destination="car-d",
        created_at_ms=0,
        deadline_ms=100,
        ttl_hops=2,
    )

    assert gpsr_greedy_only_next_hop(topology, "car-a", "car-d") == "car-b"
    assert gpsr_greedy_only_actions(
        topology,
        {"car-a": deque([1])},
        {1: message},
    ) == {"car-a": "car-b"}


def test_gpsr_greedy_only_waits_when_route_needs_recovery() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (0.0, 1.0),
            "car-c": (1.0, 1.0),
            "car-e": (2.0, 1.0),
            "car-d": (2.0, 0.0),
        },
        max_range=1.01,
    )

    assert shortest_path_next_hop(topology, "car-a", "car-d") == "car-b"
    assert gpsr_greedy_only_next_hop(topology, "car-a", "car-d") is None
