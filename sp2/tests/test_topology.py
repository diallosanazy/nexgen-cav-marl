import math

import pytest

from nexgen.topology import Topology


def make_topology(max_connectivity_range: float = 5.0) -> Topology:
    return Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=max_connectivity_range,
    )


def test_apply_positions_rebuilds_links_and_keeps_absent_nodes() -> None:
    # Cars can move apart or together, but old nodes stay saved.
    topology = make_topology()

    assert topology.apply_positions(
        0,
        {
            "vehicle-a": (0.0, 0.0),
            "vehicle-b": (3.0, 4.0),
            "vehicle-c": (6.0, 0.0),
        },
    )
    assert topology.has_edge("vehicle-a", "vehicle-b")
    assert topology.has_edge("vehicle-b", "vehicle-c")
    assert not topology.has_edge("vehicle-a", "vehicle-c")
    assert topology.get_distance("vehicle-a", "vehicle-b") == 5.0

    assert topology.apply_positions(
        100,
        {
            "vehicle-a": (0.0, 0.0),
            "vehicle-c": (2.0, 0.0),
        },
    )
    assert topology.has_edge("vehicle-a", "vehicle-c")
    assert topology.neighbors("vehicle-b") == []
    assert "vehicle-b" in topology._nodes
    assert "vehicle-a->vehicle-b" not in topology._distances
    assert topology.get_node("vehicle-c").get_transmission_loss == 0.0


def test_apply_positions_rejects_invalid_input_without_mutating_topology() -> None:
    # Bad input should fail before it changes the topology.
    topology = make_topology()

    with pytest.raises(ValueError, match="non-negative"):
        topology.apply_positions(-1, {})

    with pytest.raises(ValueError, match="cannot contain"):
        topology.apply_positions(0, {"invalid->id": (0.0, 0.0)})

    with pytest.raises(ValueError, match="finite coordinates"):
        topology.apply_positions(0, {"vehicle-a": (math.nan, 0.0)})

    assert topology._nodes == {}
    assert topology._edges == {}
    assert topology._distances == {}


def test_apply_positions_rejects_invalid_connectivity_range() -> None:
    # The allowed connection distance must be zero or more.
    topology = make_topology(-1.0)

    with pytest.raises(ValueError, match="connectivity range"):
        topology.apply_positions(0, {})