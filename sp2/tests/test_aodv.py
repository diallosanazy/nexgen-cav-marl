from nexgen.aodv import AODVRouter
from nexgen.messages import MessageSchedule, MessageStatus, ScheduledMessage
from nexgen.sim import MessageSimulator
from nexgen.topology import Topology


def make_topology(positions: dict[str, tuple[float, float]]) -> Topology:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=1.1,
    )
    topology.apply_positions(0, positions)
    return topology


def test_aodv_discovers_a_route_and_counts_control_transmissions() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (2.0, 0.0),
        }
    )
    schedule = MessageSchedule(
        [ScheduledMessage(1, "car-a", "car-c", 0, 500, 2)]
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        message_schedule=schedule,
    )
    router = AODVRouter(route_lifetime_ms=200, request_timeout_ms=100)

    # The reply must return to car-a before the two data hops can begin.
    for time_ms in range(0, 101, 10):
        simulator.step(
            time_ms,
            lambda time_ms=time_ms: router.actions(time_ms, simulator),
        )

    message = simulator.messages[1]
    metrics = simulator.get_metrics(episode_duration_ms=100)

    assert message.status is MessageStatus.DELIVERED
    assert message.delivered_at_ms == 60
    assert simulator.transmission_attempts == 2
    assert simulator.control_transmission_attempts == 4
    assert [event.control_type for event in simulator.control_events] == [
        "RREQ",
        "RREQ",
        "RREP",
        "RREP",
    ]
    assert metrics["data_transmission_attempts"] == 2
    assert metrics["control_transmission_attempts"] == 4
    assert metrics["total_transmission_attempts"] == 6
    assert metrics["transmissions_per_delivery"] == 6
    assert metrics["control_transmissions_per_delivery"] == 4


def test_aodv_retries_route_discovery_after_control_loss() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
        }
    )
    schedule = MessageSchedule(
        [ScheduledMessage(1, "car-a", "car-b", 0, 500, 1)]
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=1.0,
        message_schedule=schedule,
    )
    router = AODVRouter(route_lifetime_ms=200, request_timeout_ms=20)

    for time_ms in range(0, 31, 10):
        simulator.step(
            time_ms,
            lambda time_ms=time_ms: router.actions(time_ms, simulator),
        )

    assert simulator.messages[1].status is MessageStatus.PENDING
    assert simulator.transmission_attempts == 0
    assert simulator.control_transmission_attempts == 2
    assert all(event.lost for event in simulator.control_events)
