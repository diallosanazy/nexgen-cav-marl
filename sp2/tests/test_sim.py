import pytest

from nexgen.messages import (
    MessageEventType,
    MessageSchedule,
    MessageStatus,
    ScheduledMessage,
)
from nexgen.routing import shortest_path_actions
from nexgen.sim import (
    MessageSimulator,
    apply_waymo_frame,
    run_waymo_frames,
    run_waymo_simulation,
)
from nexgen.topology import Topology
from nexgen.waymo_adapter import VehicleRecord, WaymoFrame


def test_apply_waymo_frame_updates_topology_from_vehicle_records() -> None:
    # Two cars five meters apart should have a link.
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=5.0,
    )
    frame = WaymoFrame(
        scenario_id="scene",
        source_timestamp_s=100.0,
        sim_time_ms=0,
        vehicles=(
            VehicleRecord("vehicle-a", 0.0, 0.0),
            VehicleRecord("vehicle-b", 3.0, 4.0),
        ),
    )

    assert apply_waymo_frame(topology, frame)
    assert topology.has_edge("vehicle-a", "vehicle-b")
    assert topology.get_distance("vehicle-a", "vehicle-b") == 5.0
    assert topology.get_node("vehicle-a").position == (0.0, 0.0)


def test_run_waymo_frames_advances_clock_and_updates_topology() -> None:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=5.0,
    )
    steps: list[tuple[int, bool]] = []
    frames = (
        WaymoFrame(
            "scene",
            100.0,
            0,
            (
                VehicleRecord("vehicle-a", 0.0, 0.0),
                VehicleRecord("vehicle-b", 3.0, 4.0),
            ),
        ),
        WaymoFrame(
            "scene",
            100.1,
            100,
            (
                VehicleRecord("vehicle-a", 0.0, 0.0),
                VehicleRecord("vehicle-b", 6.0, 8.0),
            ),
        ),
    )

    final_time_ms = run_waymo_frames(
        topology,
        frames,
        lambda time_ms, current_topology: steps.append(
            (time_ms, current_topology.has_edge("vehicle-a", "vehicle-b"))
        ),
    )

    assert final_time_ms == 100
    assert [time_ms for time_ms, _ in steps] == list(range(0, 101, 10))
    assert steps[0][1]
    assert not steps[-1][1]
    assert not topology.has_edge("vehicle-a", "vehicle-b")
    assert topology.get_node("vehicle-b").position == (6.0, 8.0)


def test_run_waymo_frames_rejects_non_increasing_times() -> None:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=5.0,
    )
    frames = (
        WaymoFrame("scene", 100.0, 0, ()),
        WaymoFrame("scene", 100.0, 0, ()),
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        run_waymo_frames(topology, frames)


def test_run_waymo_simulation_connects_schedule_routing_and_mobility() -> None:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=1.1,
    )
    schedule = MessageSchedule(
        [ScheduledMessage(1, "vehicle-a", "vehicle-b", 0, 20, 1)]
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        message_schedule=schedule,
    )
    frames = (
        WaymoFrame(
            "scene",
            100.0,
            0,
            (
                VehicleRecord("vehicle-a", 0.0, 0.0),
                VehicleRecord("vehicle-b", 1.0, 0.0),
            ),
        ),
        WaymoFrame(
            "scene",
            100.1,
            100,
            (
                VehicleRecord("vehicle-a", 0.0, 0.0),
                VehicleRecord("vehicle-b", 3.0, 0.0),
            ),
        ),
    )
    decision_times: list[int] = []

    def choose_routes(
        time_ms: int,
        current_simulator: MessageSimulator,
    ) -> dict[str, str | None]:
        decision_times.append(time_ms)
        return shortest_path_actions(
            current_simulator.topology,
            current_simulator.queues,
            current_simulator.messages,
        )

    result = run_waymo_simulation(
        simulator,
        frames,
        choose_routes,
    )

    assert result.final_time_ms == 100
    assert decision_times == list(range(0, 101, 10))
    assert simulator.messages[1].status is MessageStatus.DELIVERED
    assert simulator.messages[1].delivered_at_ms == 10
    assert result.metrics["delivery_ratio"] == 1
    assert result.messages == (simulator.messages[1],)
    assert result.events[-1].event_type is MessageEventType.DELIVERED
    assert result.topology_history[-1].density == 0
    assert result.topology_history[-1].links_removed == 1
    assert result.topology_summary["links_removed"] == 1
    assert result.topology_summary["snapshot_count"] == 11