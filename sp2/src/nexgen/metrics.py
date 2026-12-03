"""
To consolidate all the metrics for the research project
* Packet counts
* Packet delivery ratio
* Throughput
* End-to-end latency
* Deadline expirations
* Drops
* Forwarding and routing overhead
* Computational cost
* ~~Topology measurements (ie link counts, degree, connected components, links added/removed per frame
                         how many traffic pairs were direct, multi-hop or unreachable)~~
* Age of Information (AoI)
* Deadline miss rate and LVR
"""
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from nexgen.messages import DropReason, Message, MessageStatus


class TopologyMetrics(TypedDict):
    device_count: int
    link_count: int
    density: float | None
    degree_by_device: dict[str, int]
    mean_degree: float | None
    connected_components: int


@dataclass(frozen=True, slots=True)
class TopologySnapshot:
    timestamp_ms: int
    device_count: int
    link_count: int
    density: float | None
    degree_by_device: Mapping[str, int]
    mean_degree: float | None
    connected_components: int
    links_added: int
    links_removed: int


def message_metrics(
    messages: Iterable[Message],
    transmission_attempts: int,
    episode_duration_ms: int,
    control_transmission_attempts: int = 0,
) -> dict[str, int | float | None | dict[str, int]]:
    if transmission_attempts < 0:
        raise ValueError("transmission_attempts must be non-negative")
    if control_transmission_attempts < 0:
        raise ValueError("control_transmission_attempts must be non-negative")
    if episode_duration_ms < 0:
        raise ValueError("episode_duration_ms must be non-negative")

    message_list = list(messages)
    message_ids = [message.message_id for message in message_list]
    if len(set(message_ids)) != len(message_ids):
        raise ValueError("message IDs must be unique")

    delivered = [
        message
        for message in message_list
        if message.status is MessageStatus.DELIVERED
    ]
    # Only packets that reached the destination count toward this average.
    delivered_hops = [message.hop_count for message in delivered]
    # Only delivered messages have a latency to measure.
    latencies: list[int] = []
    for message in delivered:
        if message.delivered_at_ms is None:
            raise ValueError(
                f"delivered message {message.message_id} has no delivery time"
            )
        latencies.append(message.delivered_at_ms - message.created_at_ms)

    latencies.sort()
    delivered_count = len(delivered)
    message_count = len(message_list)
    total_transmission_attempts = (
        transmission_attempts + control_transmission_attempts
    )
    if latencies:
        mean_latency_ms: float | None = sum(latencies) / len(latencies)
        p95_index = math.ceil(0.95 * len(latencies)) - 1
        p95_latency_ms: int | None = latencies[p95_index]
    else:
        mean_latency_ms = None
        p95_latency_ms = None

    deadline_misses = sum(
        message.deadline_missed
        or (
            message.status is MessageStatus.DELIVERED
            and message.delivered_at_ms is not None
            and message.delivered_at_ms > message.deadline_ms
        )
        or (
            message.status is not MessageStatus.DELIVERED
            and episode_duration_ms >= message.deadline_ms
        )
        for message in message_list
    )
    drop_counts = {
        reason.value: sum(
            message.drop_reason is reason for message in message_list
        )
        for reason in DropReason
    }

    return {
        "message_count": message_count,
        "delivered_count": delivered_count,
        "mean_hops_per_delivered_message": (
            sum(delivered_hops) / len(delivered_hops)
            if delivered_hops
            else None
        ),
        "delivery_ratio": (
            delivered_count / message_count if message_count else None
        ),
        "mean_latency_ms": mean_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "deadline_misses": deadline_misses,
        "deadline_miss_rate": (
            deadline_misses / message_count if message_count else None
        ),
        "throughput_per_second": (
            delivered_count / (episode_duration_ms / 1_000)
            if episode_duration_ms
            else None
        ),
        "transmissions_per_delivery": (
            total_transmission_attempts / delivered_count
            if delivered_count
            else None
        ),
        "data_transmissions_per_delivery": (
            transmission_attempts / delivered_count
            if delivered_count
            else None
        ),
        "control_transmissions_per_delivery": (
            control_transmission_attempts / delivered_count
            if delivered_count
            else None
        ),
        "data_transmission_attempts": transmission_attempts,
        "control_transmission_attempts": control_transmission_attempts,
        "total_transmission_attempts": total_transmission_attempts,
        "dropped_count": sum(
            message.status is MessageStatus.DROPPED
            for message in message_list
        ),
        "expired_count": sum(
            message.status is MessageStatus.EXPIRED
            for message in message_list
        ),
        "pending_count": sum(
            message.status is MessageStatus.PENDING
            for message in message_list
        ),
        "drop_counts": drop_counts,
    }


def topology_metrics(
    edges: Mapping[str, Sequence[str]],
) -> TopologyMetrics:
    degree_by_device: dict[str, int] = {}
    total_degree = 0

    for node_key in edges:
        degree = len(edges[node_key])
        degree_by_device[node_key] = degree
        total_degree += degree

    unvisited = set(edges)
    connected_components = 0

    while unvisited:
        # Start with one device and walk through everything it can reach.
        stack = [unvisited.pop()]
        connected_components += 1

        while stack:
            node_key = stack.pop()

            for neighbor in edges[node_key]:
                if neighbor in unvisited:
                    unvisited.remove(neighbor)
                    stack.append(neighbor)

    device_count = len(edges)
    link_count = total_degree // 2
    mean_degree = None
    if device_count > 0:
        mean_degree = total_degree / device_count
    possible_links = device_count * (device_count - 1) // 2
    density = link_count / possible_links if possible_links else None

    return {
        "device_count": device_count,
        "link_count": link_count,
        "density": density,
        "degree_by_device": degree_by_device,
        "mean_degree": mean_degree,
        "connected_components": connected_components,
    }


def topology_history_metrics(
    snapshots: Iterable[TopologySnapshot],
) -> dict[str, int | float | None]:
    snapshot_list = list(snapshots)
    if not snapshot_list:
        return {
            "snapshot_count": 0,
            "mean_device_count": None,
            "mean_link_count": None,
            "mean_density": None,
            "mean_degree": None,
            "mean_connected_components": None,
            "links_added": 0,
            "links_removed": 0,
            "link_changes": 0,
        }

    density_values = [
        snapshot.density
        for snapshot in snapshot_list
        if snapshot.density is not None
    ]
    degree_values = [
        snapshot.mean_degree
        for snapshot in snapshot_list
        if snapshot.mean_degree is not None
    ]
    links_added = sum(snapshot.links_added for snapshot in snapshot_list)
    links_removed = sum(snapshot.links_removed for snapshot in snapshot_list)

    return {
        "snapshot_count": len(snapshot_list),
        "mean_device_count": sum(
            snapshot.device_count for snapshot in snapshot_list
        )
        / len(snapshot_list),
        "mean_link_count": sum(
            snapshot.link_count for snapshot in snapshot_list
        )
        / len(snapshot_list),
        "mean_density": (
            sum(density_values) / len(density_values)
            if density_values
            else None
        ),
        "mean_degree": (
            sum(degree_values) / len(degree_values)
            if degree_values
            else None
        ),
        "mean_connected_components": sum(
            snapshot.connected_components for snapshot in snapshot_list
        )
        / len(snapshot_list),
        "links_added": links_added,
        "links_removed": links_removed,
        "link_changes": links_added + links_removed,
    }