"""A small destination-only AODV route-discovery baseline."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from enum import Enum

from nexgen.sim import MessageSimulator, NETWORK_STEP_MS


class _PacketType(str, Enum):
    RREQ = "RREQ"
    RREP = "RREP"


@dataclass(frozen=True, slots=True)
class _ControlPacket:
    packet_type: _PacketType
    origin: str
    destination: str
    request_id: int
    origin_sequence: int
    destination_sequence: int
    hop_count: int


@dataclass(frozen=True, slots=True)
class _PendingControlSend:
    packet: _ControlPacket
    destination: str | None


@dataclass(frozen=True, slots=True)
class _ControlArrival:
    arrival_time_ms: int
    source: str
    destination: str
    packet: _ControlPacket


@dataclass(frozen=True, slots=True)
class _Route:
    next_hop: str
    hop_count: int
    destination_sequence: int
    expires_at_ms: int


@dataclass(frozen=True, slots=True)
class _Discovery:
    request_id: int
    started_at_ms: int


class AODVRouter:
    """Discover routes with network-wide RREQs and destination-only RREPs.

    This first version does not use expanding-ring searches, intermediate
    replies, or RERR route maintenance.
    """

    def __init__(
        self,
        route_lifetime_ms: int = 3_000,
        request_timeout_ms: int = 1_000,
    ) -> None:
        if route_lifetime_ms <= 0:
            raise ValueError("route_lifetime_ms must be positive")
        if request_timeout_ms <= 0:
            raise ValueError("request_timeout_ms must be positive")

        self.route_lifetime_ms = route_lifetime_ms
        self.request_timeout_ms = request_timeout_ms
        self._routes: dict[tuple[str, str], _Route] = {}
        self._control_queues: dict[str, deque[_PendingControlSend]] = (
            defaultdict(deque)
        )
        self._in_flight: list[_ControlArrival] = []
        self._seen_requests: set[tuple[str, str, int]] = set()
        self._reverse_routes: dict[tuple[str, str, int], str | None] = {}
        self._discoveries: dict[tuple[str, str], _Discovery] = {}
        self._origin_sequences: dict[str, int] = defaultdict(int)
        self._destination_sequences: dict[str, int] = defaultdict(int)
        self._next_request_id = 0
        self._next_control_id = 0
        self._last_step_ms: int | None = None

    def actions(
        self,
        time_ms: int,
        simulator: MessageSimulator,
    ) -> dict[str, str | None]:
        """Advance route discovery and choose data hops for this network step."""
        self._check_step_time(time_ms)
        self._expire_routes(time_ms)
        self._process_control_arrivals(time_ms)
        self._expire_discoveries(time_ms)
        self._start_needed_discoveries(time_ms, simulator)
        control_senders = self._send_control_packets(time_ms, simulator)

        actions: dict[str, str | None] = {}
        for source, queue in sorted(simulator.queues.items()):
            if not queue or source in control_senders:
                continue
            message = simulator.messages[queue[0]]
            route = self._get_route(
                source,
                message.destination,
                time_ms,
                simulator,
            )
            if route is not None:
                actions[source] = route.next_hop

        self._last_step_ms = time_ms
        return actions

    def _check_step_time(self, time_ms: int) -> None:
        if time_ms < 0 or time_ms % NETWORK_STEP_MS:
            raise ValueError(
                f"time_ms must be a non-negative multiple of {NETWORK_STEP_MS}"
            )
        if self._last_step_ms is None:
            if time_ms != 0:
                raise ValueError("the first AODV step must start at 0 ms")
        elif time_ms != self._last_step_ms + NETWORK_STEP_MS:
            raise ValueError("AODV network steps must be consecutive")

    def _expire_routes(self, time_ms: int) -> None:
        expired = [
            key
            for key, route in self._routes.items()
            if route.expires_at_ms <= time_ms
        ]
        for key in expired:
            del self._routes[key]

    def _get_route(
        self,
        source: str,
        destination: str,
        time_ms: int,
        simulator: MessageSimulator,
    ) -> _Route | None:
        route_key = (source, destination)
        route = self._routes.get(route_key)
        if route is None:
            return None
        if (
            route.expires_at_ms <= time_ms
            or not simulator.topology.has_edge(source, route.next_hop)
        ):
            del self._routes[route_key]
            return None
        return route

    def _process_control_arrivals(self, time_ms: int) -> None:
        ready = sorted(
            (
                arrival
                for arrival in self._in_flight
                if arrival.arrival_time_ms <= time_ms
            ),
            key=lambda arrival: (
                arrival.arrival_time_ms,
                arrival.destination,
                arrival.source,
                arrival.packet.request_id,
            ),
        )
        self._in_flight = [
            arrival
            for arrival in self._in_flight
            if arrival.arrival_time_ms > time_ms
        ]

        for arrival in ready:
            if arrival.packet.packet_type is _PacketType.RREQ:
                self._receive_request(
                    arrival.destination,
                    arrival.source,
                    arrival.packet,
                )
            else:
                self._receive_reply(
                    time_ms,
                    arrival.destination,
                    arrival.source,
                    arrival.packet,
                )

    def _receive_request(
        self,
        node: str,
        sender: str,
        packet: _ControlPacket,
    ) -> None:
        request_key = (node, packet.origin, packet.request_id)
        # Forward each request once per node so the network-wide search cannot loop.
        if request_key in self._seen_requests:
            return

        self._seen_requests.add(request_key)
        self._reverse_routes[request_key] = sender
        if node == packet.destination:
            destination_sequence = max(
                self._destination_sequences[node],
                packet.destination_sequence,
            ) + 1
            self._destination_sequences[node] = destination_sequence
            reply = _ControlPacket(
                packet_type=_PacketType.RREP,
                origin=packet.origin,
                destination=node,
                request_id=packet.request_id,
                origin_sequence=packet.origin_sequence,
                destination_sequence=destination_sequence,
                hop_count=0,
            )
            self._control_queues[node].append(
                _PendingControlSend(reply, sender)
            )
            return

        forwarded_request = replace(packet, hop_count=packet.hop_count + 1)
        self._control_queues[node].append(
            _PendingControlSend(forwarded_request, None)
        )

    def _receive_reply(
        self,
        time_ms: int,
        node: str,
        sender: str,
        packet: _ControlPacket,
    ) -> None:
        route = _Route(
            next_hop=sender,
            hop_count=packet.hop_count + 1,
            destination_sequence=packet.destination_sequence,
            expires_at_ms=time_ms + self.route_lifetime_ms,
        )
        route_key = (node, packet.destination)
        existing = self._routes.get(route_key)
        if (
            existing is None
            or route.destination_sequence > existing.destination_sequence
            or (
                route.destination_sequence == existing.destination_sequence
                and route.hop_count < existing.hop_count
            )
        ):
            self._routes[route_key] = route

        if node == packet.origin:
            discovery_key = (packet.origin, packet.destination)
            discovery = self._discoveries.get(discovery_key)
            if discovery is not None and discovery.request_id == packet.request_id:
                del self._discoveries[discovery_key]
            return

        reverse_route = self._reverse_routes.get(
            (node, packet.origin, packet.request_id)
        )
        if reverse_route is None:
            return
        forwarded_reply = replace(packet, hop_count=packet.hop_count + 1)
        self._control_queues[node].append(
            _PendingControlSend(forwarded_reply, reverse_route)
        )

    def _expire_discoveries(self, time_ms: int) -> None:
        expired = [
            key
            for key, discovery in self._discoveries.items()
            if time_ms - discovery.started_at_ms >= self.request_timeout_ms
        ]
        for key in expired:
            del self._discoveries[key]

    def _start_needed_discoveries(
        self,
        time_ms: int,
        simulator: MessageSimulator,
    ) -> None:
        for source, queue in sorted(simulator.queues.items()):
            if not queue:
                continue
            message = simulator.messages[queue[0]]
            destination = message.destination
            discovery_key = (source, destination)
            if self._get_route(source, destination, time_ms, simulator):
                self._discoveries.pop(discovery_key, None)
                continue
            if discovery_key not in self._discoveries:
                self._start_discovery(time_ms, source, destination)

    def _start_discovery(
        self,
        time_ms: int,
        source: str,
        destination: str,
    ) -> None:
        self._next_request_id += 1
        request_id = self._next_request_id
        self._origin_sequences[source] += 1
        packet = _ControlPacket(
            packet_type=_PacketType.RREQ,
            origin=source,
            destination=destination,
            request_id=request_id,
            origin_sequence=self._origin_sequences[source],
            destination_sequence=self._destination_sequences[destination],
            hop_count=0,
        )
        self._seen_requests.add((source, source, request_id))
        self._reverse_routes[(source, source, request_id)] = None
        self._discoveries[(source, destination)] = _Discovery(
            request_id=request_id,
            started_at_ms=time_ms,
        )
        self._control_queues[source].append(
            _PendingControlSend(packet, None)
        )

    def _send_control_packets(
        self,
        time_ms: int,
        simulator: MessageSimulator,
    ) -> set[str]:
        control_senders: set[str] = set()
        for source in sorted(self._control_queues):
            queue = self._control_queues[source]
            if not queue:
                continue

            pending = queue.popleft()
            control_senders.add(source)
            control_id = self._next_control_id
            self._next_control_id += 1
            recipients = simulator.record_control_transmission(
                time_ms=time_ms,
                source=source,
                destination=pending.destination,
                control_id=control_id,
                control_type=pending.packet.packet_type.value,
            )
            arrival_time_ms = (
                time_ms + simulator.hop_delay_steps * NETWORK_STEP_MS
            )
            self._in_flight.extend(
                _ControlArrival(
                    arrival_time_ms=arrival_time_ms,
                    source=source,
                    destination=recipient,
                    packet=pending.packet,
                )
                for recipient in recipients
            )
        return control_senders
