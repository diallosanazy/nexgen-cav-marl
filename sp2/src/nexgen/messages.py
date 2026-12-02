"""Message data used by the V2V simulator.

TTL is stored as the number of successful hops left.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum


class MessageStatus(str, Enum):
    PENDING = "PENDING"
    DELIVERED = "DELIVERED"
    DROPPED = "DROPPED"
    EXPIRED = "EXPIRED"


class DropReason(str, Enum):
    QUEUE_OVERFLOW = "queue_overflow"
    CHANNEL_LOSS = "channel_loss"
    TTL_EXPIRED = "ttl_expired"


class MessageEventType(str, Enum):
    CREATED = "created"
    TRANSMISSION_ATTEMPT = "transmission_attempt"
    HOP_ARRIVED = "hop_arrived"
    DELIVERED = "delivered"
    DROPPED = "dropped"
    EXPIRED = "expired"
    DEADLINE_MISSED = "deadline_missed"


@dataclass(frozen=True, slots=True)
class MessageEvent:
    timestamp_ms: int
    message_id: int
    event_type: MessageEventType
    node_id: str | None = None
    peer_id: str | None = None
    drop_reason: DropReason | None = None


@dataclass(slots=True)
class Message:
    message_id: int
    source: str
    destination: str
    created_at_ms: int
    deadline_ms: int
    # This is how many successful hops the message can still take.
    ttl_hops: int
    payload: bytes = b""
    current_node: str = field(init=False)
    status: MessageStatus = MessageStatus.PENDING
    drop_reason: DropReason | None = None
    delivered_at_ms: int | None = None
    deadline_missed: bool = False
    hop_count: int = 0
    previous_node: str | None = None
    visited_nodes: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.message_id < 0:
            raise ValueError("message_id must be non-negative")
        if not self.source or not self.destination:
            raise ValueError("message source and destination are required")
        if self.created_at_ms < 0:
            raise ValueError("created_at_ms must be non-negative")
        if self.deadline_ms < self.created_at_ms:
            raise ValueError("deadline_ms cannot be before message creation")
        if self.ttl_hops <= 0:
            raise ValueError("ttl_hops must be positive")

        self.current_node = self.source
        self.visited_nodes.add(self.current_node)

    def mark_delivered(self, time_ms: int) -> None:
        if self.status is not MessageStatus.PENDING:
            raise RuntimeError("only a pending message can be delivered")
        self.status = MessageStatus.DELIVERED
        self.delivered_at_ms = time_ms
        self.deadline_missed = time_ms > self.deadline_ms

    def mark_dropped(self, reason: DropReason) -> None:
        if self.status is not MessageStatus.PENDING:
            raise RuntimeError("only a pending message can be dropped")
        self.status = MessageStatus.DROPPED
        self.drop_reason = reason
        self.deadline_missed = True

    def mark_expired(self) -> None:
        if self.status is not MessageStatus.PENDING:
            raise RuntimeError("only a pending message can expire")
        self.status = MessageStatus.EXPIRED
        self.drop_reason = DropReason.TTL_EXPIRED
        self.deadline_missed = True

    def __str__(self) -> str:
        return (
            f"Message {self.message_id}: {self.source} to "
            f"{self.destination} ({self.status.value})"
        )


@dataclass(frozen=True, slots=True)
class ScheduledMessage:
    """One message from a fixed traffic schedule."""

    message_id: int
    source: str
    destination: str
    created_at_ms: int
    deadline_ms: int
    ttl_hops: int
    payload: bytes = b""

    def __post_init__(self) -> None:
        if self.message_id < 0:
            raise ValueError("message_id must be non-negative")
        if not self.source or not self.destination:
            raise ValueError("message source and destination are required")
        if self.created_at_ms < 0:
            raise ValueError("created_at_ms must be non-negative")
        if self.deadline_ms < self.created_at_ms:
            raise ValueError("deadline_ms cannot be before message creation")
        if self.ttl_hops <= 0:
            raise ValueError("ttl_hops must be positive")

    def create_message(self) -> Message:
        return Message(
            message_id=self.message_id,
            source=self.source,
            destination=self.destination,
            created_at_ms=self.created_at_ms,
            deadline_ms=self.deadline_ms,
            ttl_hops=self.ttl_hops,
            payload=self.payload,
        )


@dataclass(frozen=True, slots=True, init=False)
class MessageSchedule:
    """An ordered schedule that can be reused for paired simulations."""

    messages: tuple[ScheduledMessage, ...]

    def __init__(self, messages: Iterable[ScheduledMessage]) -> None:
        # Sorting keeps the message timing the same in every run.
        ordered_messages = tuple(
            sorted(
                messages,
                key=lambda message: (
                    message.created_at_ms,
                    message.message_id,
                ),
            )
        )
        message_ids = [message.message_id for message in ordered_messages]
        if len(message_ids) != len(set(message_ids)):
            raise ValueError("scheduled message IDs must be unique")
        object.__setattr__(self, "messages", ordered_messages)


class MessageHistory:
    def __init__(self) -> None:
        self.log_buffer: list[Message] = []
        self.events: list[MessageEvent] = []

    def add(self, message: Message) -> None:
        self.log_buffer.append(message)
        self.record_event(
            MessageEvent(
                timestamp_ms=message.created_at_ms,
                message_id=message.message_id,
                event_type=MessageEventType.CREATED,
                node_id=message.source,
            )
        )

    def record_event(self, event: MessageEvent) -> None:
        self.events.append(event)
