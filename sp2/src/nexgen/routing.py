"""Routing choices used by the V2V simulator."""

from collections import deque
from collections.abc import Callable, Mapping
import math

from nexgen.messages import Message, MessageStatus
from nexgen.topology import Topology

NextHopSelector = Callable[[Topology, str, str], str | None]


def _queued_message_actions(
    topology: Topology,
    queues: Mapping[str, deque[int]],
    messages: Mapping[int, Message],
    select_next_hop: NextHopSelector,
) -> dict[str, str | None]:
    actions: dict[str, str | None] = {}
    for source, queue in queues.items():
        if not queue:
            continue

        message_id = queue[0]
        if message_id not in messages:
            raise RuntimeError(f"message {message_id} is missing from the list")
        message = messages[message_id]
        if message.status is not MessageStatus.PENDING:
            raise RuntimeError(f"message {message_id} is not pending")
        if message.current_node != source:
            raise RuntimeError(f"message {message_id} is in the wrong queue")

        actions[source] = select_next_hop(
            topology,
            source,
            message.destination,
        )

    return actions


def shortest_path_next_hop(
    topology: Topology,
    source: str,
    destination: str,
) -> str | None:
    """Find the first hop on a shortest path using the full current graph."""
    edges = topology.get_edges()
    if source not in edges:
        raise ValueError(f"unknown source device {source}")
    if destination not in edges:
        raise ValueError(f"unknown destination device {destination}")
    if source == destination:
        return None

    previous: dict[str, str | None] = {source: None}
    frontier = deque([source])
    while frontier:
        current = frontier.popleft()
        # Sorting keeps the choice steady when two paths have the same length.
        for neighbor in sorted(edges[current]):
            if neighbor in previous:
                continue
            previous[neighbor] = current
            if neighbor == destination:
                first_hop = destination
                while previous[first_hop] != source:
                    prior = previous[first_hop]
                    if prior is None:
                        return None
                    first_hop = prior
                return first_hop
            frontier.append(neighbor)

    return None


def shortest_path_actions(
    topology: Topology,
    queues: Mapping[str, deque[int]],
    messages: Mapping[int, Message],
) -> dict[str, str | None]:
    """Choose one next hop for each car with a queued message."""
    return _queued_message_actions(
        topology,
        queues,
        messages,
        shortest_path_next_hop,
    )


def gpsr_greedy_only_next_hop(
    topology: Topology,
    source: str,
    destination: str,
) -> str | None:
    """Choose a closer neighbor; this simple version has no recovery mode."""
    edges = topology.get_edges()
    if source not in edges:
        raise ValueError(f"unknown source device {source}")
    if destination not in edges:
        raise ValueError(f"unknown destination device {destination}")
    if source == destination:
        return None

    destination_position = topology.get_node(destination).get_position
    source_distance = math.dist(
        topology.get_node(source).get_position,
        destination_position,
    )
    closer_neighbors: list[tuple[float, str]] = []
    for neighbor in edges[source]:
        neighbor_distance = math.dist(
            topology.get_node(neighbor).get_position,
            destination_position,
        )
        if neighbor_distance < source_distance:
            closer_neighbors.append((neighbor_distance, neighbor))
    if not closer_neighbors:
        return None

    return min(closer_neighbors)[1]


def gpsr_greedy_only_actions(
    topology: Topology,
    queues: Mapping[str, deque[int]],
    messages: Mapping[int, Message],
) -> dict[str, str | None]:
    """Choose greedy GPSR hops for queued messages, or wait at a local minimum."""
    return _queued_message_actions(
        topology,
        queues,
        messages,
        gpsr_greedy_only_next_hop,
    )
