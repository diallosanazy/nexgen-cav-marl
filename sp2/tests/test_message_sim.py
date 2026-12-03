import pytest

from nexgen.messages import (
    DropReason,
    Message,
    MessageEventType,
    MessageSchedule,
    MessageStatus,
    ScheduledMessage,
)
from nexgen.sim import MessageSimulator
from nexgen.topology import Topology


# These tests check what happens when messages move between cars.
def make_topology(
    positions: dict[str, tuple[float, float]],
    max_range: float = 5.0,
) -> Topology:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=max_range,
    )
    topology.apply_positions(0, positions)
    return topology


def make_message(
    message_id: int,
    source: str,
    destination: str,
    deadline_ms: int = 100,
    ttl_hops: int = 3,
) -> Message:
    return Message(
        message_id=message_id,
        source=source,
        destination=destination,
        created_at_ms=0,
        deadline_ms=deadline_ms,
        ttl_hops=ttl_hops,
    )


def test_message_delivers_after_one_10ms_hop() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (3.0, 4.0)})
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = make_message(1, "car-a", "car-b", deadline_ms=10, ttl_hops=1)

    assert simulator.add_message(message)
    simulator.step(0, {"car-a": "car-b"})
    assert message.status is MessageStatus.PENDING

    simulator.step(10, {})

    assert message.status is MessageStatus.DELIVERED
    assert message.delivered_at_ms == 10
    assert message.hop_count == 1
    assert not message.deadline_missed
    assert simulator.transmission_attempts == 1


def test_late_message_can_still_be_delivered() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = make_message(1, "car-a", "car-b", deadline_ms=5, ttl_hops=1)

    simulator.add_message(message)
    simulator.step(0, {"car-a": "car-b"})
    simulator.step(10, {})

    assert message.status is MessageStatus.DELIVERED
    assert message.deadline_missed
    assert simulator.history.events[-1].event_type is (
        MessageEventType.DEADLINE_MISSED
    )


def test_channel_loss_drops_message_without_retry() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=1.0,
    )
    message = make_message(1, "car-a", "car-b")

    simulator.add_message(message)
    simulator.step(0, {"car-a": "car-b"})

    assert message.status is MessageStatus.DROPPED
    assert message.drop_reason is DropReason.CHANNEL_LOSS
    assert simulator.in_flight == {}
    assert simulator.transmission_attempts == 1


def test_ttl_expires_after_a_successful_hop_to_another_car() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (2.0, 0.0),
        },
        max_range=1.1,
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = make_message(1, "car-a", "car-c", ttl_hops=1)

    simulator.add_message(message)
    simulator.step(0, {"car-a": "car-b"})
    simulator.step(10, {})

    assert message.status is MessageStatus.EXPIRED
    assert message.current_node == "car-b"
    assert message.drop_reason is DropReason.TTL_EXPIRED


def test_full_receiver_queue_drops_incoming_message() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (2.0, 0.0),
        }
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=1,
        per_hop_loss_probability=0.0,
    )
    waiting_message = make_message(1, "car-b", "car-a")
    incoming_message = make_message(2, "car-a", "car-c")

    assert simulator.add_message(waiting_message)
    assert simulator.add_message(incoming_message)
    simulator.step(0, {"car-a": "car-b"})
    simulator.step(10, {})

    assert waiting_message.status is MessageStatus.PENDING
    assert incoming_message.status is MessageStatus.DROPPED
    assert incoming_message.drop_reason is DropReason.QUEUE_OVERFLOW


def test_new_message_is_dropped_when_its_queue_is_full() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})
    simulator = MessageSimulator(
        topology,
        queue_capacity=1,
        per_hop_loss_probability=0.0,
    )
    first_message = make_message(1, "car-a", "car-b")
    extra_message = make_message(2, "car-a", "car-b")

    assert simulator.add_message(first_message)
    assert not simulator.add_message(extra_message)
    assert extra_message.status is MessageStatus.DROPPED
    assert extra_message.drop_reason is DropReason.QUEUE_OVERFLOW


def test_longer_hop_delay_keeps_message_in_flight() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        hop_delay_steps=2,
    )
    message = make_message(1, "car-a", "car-b")

    simulator.add_message(message)
    simulator.step(0, {"car-a": "car-b"})
    simulator.step(10, {})
    assert message.status is MessageStatus.PENDING
    assert message.message_id in simulator.in_flight

    simulator.step(20, {})

    assert message.status is MessageStatus.DELIVERED
    assert message.delivered_at_ms == 20


def test_simulator_returns_metrics_for_its_message_history() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = make_message(1, "car-a", "car-b", deadline_ms=10, ttl_hops=1)

    simulator.add_message(message)
    simulator.step(0, {"car-a": "car-b"})
    simulator.step(10, {})
    metrics = simulator.get_metrics(episode_duration_ms=10)

    assert simulator.history.log_buffer == [message]
    assert [
        event.event_type for event in simulator.history.events
    ] == [
        MessageEventType.CREATED,
        MessageEventType.TRANSMISSION_ATTEMPT,
        MessageEventType.HOP_ARRIVED,
        MessageEventType.DELIVERED,
    ]
    assert metrics["delivery_ratio"] == 1
    # This packet arrived after one successful hop.
    assert metrics["mean_hops_per_delivered_message"] == 1
    assert metrics["mean_latency_ms"] == 10
    assert metrics["transmissions_per_delivery"] == 1


def test_scheduled_message_is_added_before_routing_at_its_time() -> None:
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})
    schedule = MessageSchedule(
        [
            ScheduledMessage(
                message_id=1,
                source="car-a",
                destination="car-b",
                created_at_ms=10,
                deadline_ms=100,
                ttl_hops=1,
            )
        ]
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        message_schedule=schedule,
    )
    second_simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        message_schedule=schedule,
    )

    simulator.step(0, {})
    second_simulator.step(0, {})
    assert simulator.messages == {}

    simulator.step(10, {"car-a": "car-b"})
    second_simulator.step(10, {})
    assert simulator.messages[1].status is MessageStatus.PENDING
    assert simulator.messages[1].message_id in simulator.in_flight
    assert second_simulator.messages[1].status is MessageStatus.PENDING
    assert simulator.messages[1] is not second_simulator.messages[1]

    simulator.step(20, {})
    assert simulator.messages[1].status is MessageStatus.DELIVERED
    assert second_simulator.messages[1].status is MessageStatus.PENDING


def test_message_schedule_sorts_entries_and_rejects_duplicate_ids() -> None:
    later_message = ScheduledMessage(2, "car-a", "car-b", 20, 100, 1)
    earlier_message = ScheduledMessage(1, "car-a", "car-b", 10, 100, 1)
    schedule = MessageSchedule([later_message, earlier_message])

    assert schedule.messages == (earlier_message, later_message)
    with pytest.raises(ValueError, match="IDs must be unique"):
        MessageSchedule([earlier_message, earlier_message])


def test_simulator_rejects_schedule_times_between_network_steps() -> None:
    schedule = MessageSchedule(
        [ScheduledMessage(1, "car-a", "car-b", 5, 100, 1)]
    )
    topology = make_topology({"car-a": (0.0, 0.0), "car-b": (1.0, 0.0)})

    with pytest.raises(ValueError, match="network steps"):
        MessageSimulator(
            topology,
            queue_capacity=2,
            per_hop_loss_probability=0.0,
            message_schedule=schedule,
        )


def test_message_simulator_rejects_a_non_neighbor_action() -> None:
    topology = make_topology(
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (20.0, 0.0),
        }
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = make_message(1, "car-a", "car-b")
    simulator.add_message(message)

    with pytest.raises(ValueError, match="non-neighbor"):
        simulator.step(0, {"car-a": "car-c"})

    assert list(simulator.queues["car-a"]) == [message.message_id]
