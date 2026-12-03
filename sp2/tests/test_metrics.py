import pytest

from nexgen.messages import DropReason, Message
from nexgen.metrics import (
    message_metrics,
    topology_history_metrics,
    topology_metrics,
)


# These tests check the results we report for each message.
def make_message(
    message_id: int,
    deadline_ms: int = 100,
) -> Message:
    return Message(
        message_id=message_id,
        source="car-a",
        destination="car-b",
        created_at_ms=0,
        deadline_ms=deadline_ms,
        ttl_hops=3,
    )


def test_message_metrics_counts_delivery_delay_and_drops() -> None:
    on_time = make_message(1, deadline_ms=10)
    on_time.hop_count = 1
    on_time.mark_delivered(10)
    late = make_message(2, deadline_ms=10)
    late.hop_count = 3
    late.mark_delivered(20)
    pending = make_message(3, deadline_ms=2_000)
    pending.hop_count = 2
    dropped = make_message(4)
    dropped.mark_dropped(DropReason.CHANNEL_LOSS)

    metrics = message_metrics(
        [on_time, late, pending, dropped],
        transmission_attempts=6,
        episode_duration_ms=2_000,
    )

    assert metrics["message_count"] == 4
    assert metrics["delivered_count"] == 2
    # Pending and dropped packets do not affect the delivered-hop average.
    assert metrics["mean_hops_per_delivered_message"] == 2
    assert metrics["delivery_ratio"] == 0.5
    assert metrics["mean_latency_ms"] == 15
    assert metrics["p95_latency_ms"] == 20
    assert metrics["deadline_misses"] == 3
    assert metrics["deadline_miss_rate"] == 0.75
    assert metrics["throughput_per_second"] == 1
    assert metrics["transmissions_per_delivery"] == 3
    assert metrics["dropped_count"] == 1
    assert metrics["pending_count"] == 1
    assert metrics["drop_counts"] == {
        "queue_overflow": 0,
        "channel_loss": 1,
        "ttl_expired": 0,
    }


def test_message_metrics_uses_none_when_no_message_was_delivered() -> None:
    pending = make_message(1, deadline_ms=100)

    metrics = message_metrics(
        [pending],
        transmission_attempts=0,
        episode_duration_ms=50,
    )

    assert metrics["delivery_ratio"] == 0
    assert metrics["mean_hops_per_delivered_message"] is None
    assert metrics["mean_latency_ms"] is None
    assert metrics["p95_latency_ms"] is None
    assert metrics["deadline_misses"] == 0
    assert metrics["transmissions_per_delivery"] is None


def test_message_metrics_rejects_duplicate_message_ids() -> None:
    message = make_message(1)

    with pytest.raises(ValueError, match="unique"):
        message_metrics([message, message], 0, 100)


def test_message_metrics_reports_data_and_control_transmissions_separately() -> None:
    delivered = make_message(1)
    delivered.mark_delivered(20)

    metrics = message_metrics(
        [delivered],
        transmission_attempts=2,
        episode_duration_ms=100,
        control_transmission_attempts=3,
    )

    assert metrics["data_transmission_attempts"] == 2
    assert metrics["control_transmission_attempts"] == 3
    assert metrics["total_transmission_attempts"] == 5
    assert metrics["transmissions_per_delivery"] == 5
    assert metrics["data_transmissions_per_delivery"] == 2
    assert metrics["control_transmissions_per_delivery"] == 3


def test_topology_metrics_counts_degree_density_and_components() -> None:
    metrics = topology_metrics(
        {
            "car-a": ["car-b"],
            "car-b": ["car-a", "car-c"],
            "car-c": ["car-b"],
            "car-d": [],
        }
    )

    assert metrics["device_count"] == 4
    assert metrics["link_count"] == 2
    assert metrics["density"] == pytest.approx(1 / 3)
    assert metrics["degree_by_device"] == {
        "car-a": 1,
        "car-b": 2,
        "car-c": 1,
        "car-d": 0,
    }
    assert metrics["mean_degree"] == 1
    assert metrics["connected_components"] == 2


@pytest.mark.parametrize("edges", [{}, {"car-a": []}])
def test_topology_metrics_marks_density_undefined_with_fewer_than_two_nodes(
    edges: dict[str, list[str]],
) -> None:
    assert topology_metrics(edges)["density"] is None


def test_topology_history_metrics_sums_link_changes() -> None:
    from nexgen.metrics import TopologySnapshot

    summary = topology_history_metrics(
        [
            TopologySnapshot(0, 2, 0, 0.0, {"a": 0, "b": 0}, 0.0, 2, 1, 0),
            TopologySnapshot(10, 2, 1, 1.0, {"a": 1, "b": 1}, 1.0, 1, 0, 1),
        ]
    )

    assert summary["snapshot_count"] == 2
    assert summary["mean_density"] == 0.5
    assert summary["mean_connected_components"] == 1.5
    assert summary["links_added"] == 1
    assert summary["links_removed"] == 1
    assert summary["link_changes"] == 2