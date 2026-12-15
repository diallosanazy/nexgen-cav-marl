"""Run Waymo frames and V2V message steps.

The network clock moves every 10 ms, while Waymo positions update every 100 ms.
Routing methods are in routing.py and AODV control traffic uses this simulator.
"""
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
import hashlib
import math

import simpy

from nexgen.messages import (
    DropReason,
    Message,
    MessageEvent,
    MessageEventType,
    MessageHistory,
    MessageSchedule,
    MessageStatus,
)
from nexgen.metrics import (
    TopologySnapshot,
    message_metrics,
    topology_history_metrics,
    topology_metrics,
)
from nexgen.topology import Topology
from nexgen.waymo_adapter import WaymoFrame

NETWORK_STEP_MS = 10


def apply_waymo_frame(topology: Topology, frame: WaymoFrame) -> bool:
    """Apply a normalized Waymo frame to the simulator's network topology."""
    # Send this frame's car positions to the topology.
    positions = {
        vehicle.track_id: (vehicle.x_m, vehicle.y_m)
        for vehicle in frame.vehicles
    }
    return topology.apply_positions(frame.sim_time_ms, positions)


def _schedule_waymo_frames(
    environment: simpy.Environment,
    topology: Topology,
    frames: Iterable[WaymoFrame],
    on_network_step: Callable[[int, Topology], None] | None,
) -> Iterator[simpy.Event]:
    frame_iterator = iter(frames)
    first_frame = next(frame_iterator, None)
    if first_frame is None:
        return
    if first_frame.sim_time_ms != 0:
        raise ValueError("the first frame must start at 0 ms")
    if not apply_waymo_frame(topology, first_frame):
        raise RuntimeError(
            f"could not apply Waymo frame at {first_frame.sim_time_ms} ms"
        )
    if on_network_step is not None:
        on_network_step(0, topology)

    last_time_ms = first_frame.sim_time_ms
    for frame in frame_iterator:
        if frame.sim_time_ms <= last_time_ms:
            raise ValueError("frame times must be strictly increasing")
        if frame.sim_time_ms % NETWORK_STEP_MS:
            raise ValueError(
                f"frame time must line up with {NETWORK_STEP_MS} ms network steps"
            )

        while environment.now < frame.sim_time_ms:
            # Wait one network step before moving the clock forward.
            yield environment.timeout(NETWORK_STEP_MS)
            if environment.now == frame.sim_time_ms:
                if not apply_waymo_frame(topology, frame):
                    raise RuntimeError(
                        f"could not apply Waymo frame at {frame.sim_time_ms} ms"
                    )
            if on_network_step is not None:
                on_network_step(int(environment.now), topology)
        last_time_ms = frame.sim_time_ms


def run_waymo_frames(
    topology: Topology,
    frames: Iterable[WaymoFrame],
    on_network_step: Callable[[int, Topology], None] | None = None,
) -> int:
    """Run frames on a 10 ms clock and return the final time in milliseconds."""
    environment = simpy.Environment()
    environment.process(
        _schedule_waymo_frames(
            environment,
            topology,
            frames,
            on_network_step,
        )
    )
    environment.run()
    return environment.now


@dataclass(frozen=True, slots=True)
class _InFlightTransmission:
    message_id: int
    destination: str
    arrival_time_ms: int


@dataclass(frozen=True, slots=True)
class SimulationResult:
    final_time_ms: int
    metrics: dict[str, int | float | None | dict[str, int]]
    messages: tuple[Message, ...]
    events: tuple[MessageEvent, ...]
    topology_summary: dict[str, int | float | None]
    topology_history: tuple[TopologySnapshot, ...]
    control_events: tuple["ControlTransmissionEvent", ...]


@dataclass(frozen=True, slots=True)
class ControlTransmissionEvent:
    timestamp_ms: int
    control_id: int
    control_type: str
    source: str
    destination: str | None
    delivered_to: tuple[str, ...]
    lost: bool


class TopologyHistoryRecorder:
    def __init__(self) -> None:
        self._snapshots: list[TopologySnapshot] = []
        self._previous_links: set[tuple[str, str]] | None = None

    @property
    def snapshots(self) -> tuple[TopologySnapshot, ...]:
        return tuple(self._snapshots)

    def record(self, time_ms: int, topology: Topology) -> None:
        if time_ms < 0:
            raise ValueError("time_ms must be non-negative")
        if self._snapshots and time_ms <= self._snapshots[-1].timestamp_ms:
            raise ValueError("topology snapshot times must be increasing")

        edges = topology.get_edges()
        current_links = {
            (source, neighbor)
            for source, neighbors in edges.items()
            for neighbor in neighbors
            if source < neighbor
        }
        added_links = (
            len(current_links - self._previous_links)
            if self._previous_links is not None
            else 0
        )
        removed_links = (
            len(self._previous_links - current_links)
            if self._previous_links is not None
            else 0
        )
        metrics = topology_metrics(edges)
        self._snapshots.append(
            TopologySnapshot(
                timestamp_ms=time_ms,
                device_count=metrics["device_count"],
                link_count=metrics["link_count"],
                density=metrics["density"],
                degree_by_device=metrics["degree_by_device"],
                mean_degree=metrics["mean_degree"],
                connected_components=metrics["connected_components"],
                links_added=added_links,
                links_removed=removed_links,
            )
        )
        self._previous_links = current_links


class MessageSimulator:
    """Move queued messages one hop at a time using the current topology."""

    def __init__(
        self,
        topology: Topology,
        queue_capacity: int,
        per_hop_loss_probability: float,
        random_seed: int = 0,
        hop_delay_steps: int = 1,
        message_schedule: MessageSchedule | None = None,
    ) -> None:
        if queue_capacity <= 0:
            raise ValueError("queue_capacity must be positive")
        if (
            not math.isfinite(per_hop_loss_probability)
            or not 0 <= per_hop_loss_probability <= 1
        ):
            raise ValueError("per-hop loss probability must be between 0 and 1")
        if hop_delay_steps <= 0:
            raise ValueError("hop_delay_steps must be positive")

        self.topology = topology
        self.queue_capacity = queue_capacity
        self.per_hop_loss_probability = per_hop_loss_probability
        self.random_seed = random_seed
        self.hop_delay_steps = hop_delay_steps
        self.message_schedule = message_schedule or MessageSchedule(())
        if any(
            scheduled.created_at_ms % NETWORK_STEP_MS
            for scheduled in self.message_schedule.messages
        ):
            raise ValueError(
                f"scheduled message times must line up with "
                f"{NETWORK_STEP_MS} ms network steps"
            )
        self._next_scheduled_message_index = 0
        self.queues: dict[str, deque[int]] = {}
        self.messages: dict[int, Message] = {}
        self.history = MessageHistory()
        self.in_flight: dict[int, _InFlightTransmission] = {}
        self.transmission_attempts = 0
        self.control_transmission_attempts = 0
        self.control_events: list[ControlTransmissionEvent] = []
        self.drop_counts: Counter[DropReason] = Counter()
        self._last_step_ms: int | None = None
        self._prepared_step_ms: int | None = None
        self._sync_queues()

    def _sync_queues(self) -> None:
        for device_id in self.topology.get_edges():
            self.queues.setdefault(device_id, deque())

    def add_message(self, message: Message) -> bool:
        if message.message_id in self.messages:
            raise ValueError(f"duplicate message ID {message.message_id}")
        if message.status is not MessageStatus.PENDING:
            raise ValueError("new messages must be pending")

        self._sync_queues()
        if message.source not in self.queues:
            raise ValueError(f"unknown source device {message.source}")
        if message.destination not in self.queues:
            raise ValueError(f"unknown destination device {message.destination}")

        self.messages[message.message_id] = message
        self.history.add(message)
        if message.source == message.destination:
            message.mark_delivered(message.created_at_ms)
            self.history.record_event(
                MessageEvent(
                    timestamp_ms=message.created_at_ms,
                    message_id=message.message_id,
                    event_type=MessageEventType.DELIVERED,
                    node_id=message.destination,
                )
            )
            return True

        source_queue = self.queues[message.source]
        if len(source_queue) >= self.queue_capacity:
            self._drop_message(
                message,
                DropReason.QUEUE_OVERFLOW,
                message.created_at_ms,
            )
            return False

        source_queue.append(message.message_id)
        return True

    def step(
        self,
        time_ms: int,
        actions: Mapping[str, str | None]
        | Callable[[], Mapping[str, str | None]],
    ) -> None:
        self.prepare_step(time_ms)
        selected_actions = actions() if callable(actions) else actions
        self._validate_actions(selected_actions)
        self._attempt_transmissions(time_ms, selected_actions)
        self._last_step_ms = time_ms
        self._prepared_step_ms = None

    def prepare_step(self, time_ms: int) -> None:
        """Apply arrivals and scheduled traffic before choosing this step's actions."""
        if self._prepared_step_ms == time_ms:
            return
        if self._prepared_step_ms is not None:
            raise RuntimeError(
                f"network step {self._prepared_step_ms} is already prepared"
            )
        if time_ms < 0 or time_ms % NETWORK_STEP_MS:
            raise ValueError(
                f"time_ms must be a non-negative multiple of {NETWORK_STEP_MS}"
            )
        if self._last_step_ms is None:
            if time_ms != 0:
                raise ValueError("the first network step must start at 0 ms")
        elif time_ms != self._last_step_ms + NETWORK_STEP_MS:
            raise ValueError("network steps must be consecutive")

        self._sync_queues()
        self._finish_arrivals(time_ms)
        self._add_scheduled_messages(time_ms)
        for message in self.messages.values():
            if (
                message.status is MessageStatus.PENDING
                and time_ms >= message.deadline_ms
                and not message.deadline_missed
            ):
                message.deadline_missed = True
                self.history.record_event(
                    MessageEvent(
                        timestamp_ms=time_ms,
                        message_id=message.message_id,
                        event_type=MessageEventType.DEADLINE_MISSED,
                        node_id=message.current_node,
                    )
                )

        self._prepared_step_ms = time_ms

    def _add_scheduled_messages(self, time_ms: int) -> None:
        # Add this step's traffic before the routing decision.
        scheduled_messages = self.message_schedule.messages
        while self._next_scheduled_message_index < len(scheduled_messages):
            scheduled = scheduled_messages[
                self._next_scheduled_message_index
            ]
            if scheduled.created_at_ms > time_ms:
                return
            if scheduled.created_at_ms < time_ms:
                raise RuntimeError(
                    f"missed scheduled message {scheduled.message_id} at "
                    f"{scheduled.created_at_ms} ms"
                )

            self.add_message(scheduled.create_message())
            self._next_scheduled_message_index += 1

    def get_metrics(
        self,
        episode_duration_ms: int,
    ) -> dict[str, int | float | None | dict[str, int]]:
        return message_metrics(
            self.history.log_buffer,
            self.transmission_attempts,
            episode_duration_ms,
            self.control_transmission_attempts,
        )

    def get_result(
        self,
        final_time_ms: int,
        topology_history: Iterable[TopologySnapshot] = (),
    ) -> SimulationResult:
        snapshots = tuple(topology_history)
        return SimulationResult(
            final_time_ms=final_time_ms,
            metrics=self.get_metrics(final_time_ms),
            messages=tuple(self.history.log_buffer),
            events=tuple(self.history.events),
            topology_summary=topology_history_metrics(snapshots),
            topology_history=snapshots,
            control_events=tuple(self.control_events),
        )

    def record_control_transmission(
        self,
        time_ms: int,
        source: str,
        destination: str | None,
        control_id: int,
        control_type: str,
    ) -> tuple[str, ...]:
        if time_ms < 0 or time_ms % NETWORK_STEP_MS:
            raise ValueError(
                f"time_ms must be a non-negative multiple of {NETWORK_STEP_MS}"
            )
        self._sync_queues()
        if source not in self.queues:
            raise ValueError(f"unknown source device {source}")

        edges = self.topology.get_edges()
        if destination is None:
            recipients = tuple(sorted(edges[source]))
            loss_target = "broadcast"
            link_available = True
        else:
            if destination not in self.queues:
                raise ValueError(f"unknown destination device {destination}")
            recipients = (destination,)
            loss_target = destination
            link_available = self.topology.has_edge(source, destination)

        self.control_transmission_attempts += 1
        lost = (
            not link_available
            or self._is_control_lost(
                time_ms,
                source,
                loss_target,
                control_id,
                control_type,
            )
        )
        delivered_to = () if lost else recipients
        self.control_events.append(
            ControlTransmissionEvent(
                timestamp_ms=time_ms,
                control_id=control_id,
                control_type=control_type,
                source=source,
                destination=destination,
                delivered_to=delivered_to,
                lost=lost,
            )
        )
        return delivered_to

    def _validate_actions(self, actions: Mapping[str, str | None]) -> None:
        for source, destination in actions.items():
            if source not in self.queues:
                raise ValueError(f"unknown source device {source}")
            if destination is not None and not self.topology.has_edge(
                source,
                destination,
            ):
                raise ValueError(
                    f"{source} cannot send to non-neighbor {destination}"
                )

    def _finish_arrivals(self, time_ms: int) -> None:
        ready = sorted(
            (
                transmission
                for transmission in self.in_flight.values()
                if transmission.arrival_time_ms <= time_ms
            ),
            key=lambda transmission: (
                transmission.arrival_time_ms,
                transmission.message_id,
            ),
        )

        for transmission in ready:
            del self.in_flight[transmission.message_id]
            message = self.messages[transmission.message_id]
            previous_node = message.current_node
            message.previous_node = previous_node
            message.current_node = transmission.destination
            message.visited_nodes.add(message.current_node)
            message.hop_count += 1
            message.ttl_hops -= 1
            self.history.record_event(
                MessageEvent(
                    timestamp_ms=time_ms,
                    message_id=message.message_id,
                    event_type=MessageEventType.HOP_ARRIVED,
                    node_id=previous_node,
                    peer_id=transmission.destination,
                )
            )

            if message.current_node == message.destination:
                was_deadline_missed = message.deadline_missed
                message.mark_delivered(time_ms)
                self.history.record_event(
                    MessageEvent(
                        timestamp_ms=time_ms,
                        message_id=message.message_id,
                        event_type=MessageEventType.DELIVERED,
                        node_id=message.destination,
                    )
                )
                if message.deadline_missed and not was_deadline_missed:
                    self.history.record_event(
                        MessageEvent(
                            timestamp_ms=time_ms,
                            message_id=message.message_id,
                            event_type=MessageEventType.DEADLINE_MISSED,
                            node_id=message.destination,
                        )
                    )
            elif message.ttl_hops == 0:
                self._drop_message(
                    message,
                    DropReason.TTL_EXPIRED,
                    time_ms,
                )
            else:
                destination_queue = self.queues[transmission.destination]
                if len(destination_queue) >= self.queue_capacity:
                    self._drop_message(
                        message,
                        DropReason.QUEUE_OVERFLOW,
                        time_ms,
                    )
                else:
                    destination_queue.append(message.message_id)

    def _attempt_transmissions(
        self,
        time_ms: int,
        actions: Mapping[str, str | None],
    ) -> None:
        for source, destination in sorted(actions.items()):
            if destination is None:
                continue

            source_queue = self.queues[source]
            if not source_queue:
                raise ValueError(f"{source} has no message to send")

            message_id = source_queue[0]
            message = self.messages[message_id]
            if message.current_node != source:
                raise RuntimeError(
                    f"message {message_id} is in the wrong device queue"
                )

            source_queue.popleft()
            self.transmission_attempts += 1
            self.history.record_event(
                MessageEvent(
                    timestamp_ms=time_ms,
                    message_id=message.message_id,
                    event_type=MessageEventType.TRANSMISSION_ATTEMPT,
                    node_id=source,
                    peer_id=destination,
                )
            )
            if self._is_lost(time_ms, source, destination, message):
                self._drop_message(
                    message,
                    DropReason.CHANNEL_LOSS,
                    time_ms,
                )
                continue

            self.in_flight[message_id] = _InFlightTransmission(
                message_id=message_id,
                destination=destination,
                arrival_time_ms=(
                    time_ms + self.hop_delay_steps * NETWORK_STEP_MS
                ),
            )

    def _is_lost(
        self,
        time_ms: int,
        source: str,
        destination: str,
        message: Message,
    ) -> bool:
        key = repr(
            (
                self.random_seed,
                time_ms,
                source,
                destination,
                message.message_id,
                message.hop_count,
            )
        ).encode("utf-8")
        random_value = int.from_bytes(
            hashlib.sha256(key).digest()[:8],
            "big",
        ) / (1 << 64)
        return random_value < self.per_hop_loss_probability

    def _is_control_lost(
        self,
        time_ms: int,
        source: str,
        destination: str,
        control_id: int,
        control_type: str,
    ) -> bool:
        key = repr(
            (
                self.random_seed,
                "control",
                time_ms,
                source,
                destination,
                control_id,
                control_type,
            )
        ).encode("utf-8")
        random_value = int.from_bytes(
            hashlib.sha256(key).digest()[:8],
            "big",
        ) / (1 << 64)
        return random_value < self.per_hop_loss_probability

    def _drop_message(
        self,
        message: Message,
        reason: DropReason,
        time_ms: int,
    ) -> None:
        was_deadline_missed = message.deadline_missed
        if reason is DropReason.TTL_EXPIRED:
            message.mark_expired()
            event_type = MessageEventType.EXPIRED
        else:
            message.mark_dropped(reason)
            event_type = MessageEventType.DROPPED
        self.history.record_event(
            MessageEvent(
                timestamp_ms=time_ms,
                message_id=message.message_id,
                event_type=event_type,
                node_id=message.current_node,
                drop_reason=reason,
            )
        )
        if message.deadline_missed and not was_deadline_missed:
            self.history.record_event(
                MessageEvent(
                    timestamp_ms=time_ms,
                    message_id=message.message_id,
                    event_type=MessageEventType.DEADLINE_MISSED,
                    node_id=message.current_node,
                )
            )
        self.drop_counts[reason] += 1


def run_waymo_simulation(
    message_simulator: MessageSimulator,
    frames: Iterable[WaymoFrame],
    action_provider: Callable[
        [int, MessageSimulator],
        Mapping[str, str | None],
    ],
) -> SimulationResult:
    """Run scheduled messages and routing actions on the Waymo network clock."""
    topology_history = TopologyHistoryRecorder()

    def run_message_step(time_ms: int, topology: Topology) -> None:
        topology_history.record(time_ms, topology)
        message_simulator.step(
            time_ms,
            lambda: action_provider(time_ms, message_simulator),
        )

    final_time_ms = run_waymo_frames(
        message_simulator.topology,
        frames,
        run_message_step,
    )
    return message_simulator.get_result(
        final_time_ms,
        topology_history.snapshots,
    )