"""Waymo scenario data models for the V2V simulator."""

import math
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import google_crc32c


@dataclass(frozen=True, slots=True)
class MotionState:
    valid: bool
    x: float | None = None
    y: float | None = None
    velocity_x: float | None = None
    velocity_y: float | None = None

    @property
    def has_position(self) -> bool:
        return (
            self.valid
            and self.x is not None
            and self.y is not None
            and math.isfinite(self.x)
            and math.isfinite(self.y)
        )


@dataclass(frozen=True, slots=True)
class VehicleTrack:
    track_id: int
    states: tuple[MotionState, ...]


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    timestamps: tuple[float, ...]
    vehicles: tuple[VehicleTrack, ...]


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    # Read one protobuf number so the next field starts in the right place.
    value = 0

    for shift in range(0, 70, 7):
        if offset >= len(data):
            raise ValueError("truncated protobuf varint")

        byte = data[offset]
        offset += 1

        if shift == 63 and byte > 1:
            raise ValueError("protobuf varint exceeds 64 bits")

        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset

    raise ValueError("protobuf varint exceeds 64 bits")


def _iter_protobuf_fields(
    data: bytes,
) -> Iterator[tuple[int, int, int | bytes]]:
    # Walk through the protobuf fields we need from this record.
    offset = 0

    while offset < len(data):
        tag, offset = _read_varint(data, offset)
        field_number = tag >> 3
        wire_type = tag & 0x07

        if field_number == 0:
            raise ValueError("invalid protobuf field number 0")

        if wire_type == 0:
            value, offset = _read_varint(data, offset)
        elif wire_type == 1:
            end = offset + 8
            if end > len(data):
                raise ValueError("truncated protobuf fixed64 field")
            value = data[offset:end]
            offset = end
        elif wire_type == 2:
            length, offset = _read_varint(data, offset)
            end = offset + length
            if end > len(data):
                raise ValueError("truncated protobuf length-delimited field")
            value = data[offset:end]
            offset = end
        elif wire_type == 5:
            end = offset + 4
            if end > len(data):
                raise ValueError("truncated protobuf fixed32 field")
            value = data[offset:end]
            offset = end
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")

        yield field_number, wire_type, value


def _parse_motion_state(data: bytes) -> MotionState:
    # Read one vehicle's position and speed for one frame.
    valid = False
    x: float | None = None
    y: float | None = None
    velocity_x: float | None = None
    velocity_y: float | None = None

    for field_number, wire_type, value in _iter_protobuf_fields(data):
        if field_number == 2 and wire_type == 1:
            if not isinstance(value, bytes):
                raise ValueError("Waymo x field must be fixed64")
            x = struct.unpack("<d", value)[0]
        elif field_number == 3 and wire_type == 1:
            if not isinstance(value, bytes):
                raise ValueError("Waymo y field must be fixed64")
            y = struct.unpack("<d", value)[0]
        elif field_number == 9 and wire_type == 5:
            if not isinstance(value, bytes):
                raise ValueError("Waymo velocity_x field must be fixed32")
            velocity_x = struct.unpack("<f", value)[0]
        elif field_number == 10 and wire_type == 5:
            if not isinstance(value, bytes):
                raise ValueError("Waymo velocity_y field must be fixed32")
            velocity_y = struct.unpack("<f", value)[0]
        elif field_number == 11 and wire_type == 0:
            if not isinstance(value, int):
                raise ValueError("Waymo valid field must be a varint")
            valid = bool(value)

    return MotionState(
        valid=valid,
        x=x,
        y=y,
        velocity_x=velocity_x,
        velocity_y=velocity_y,
    )


def _parse_track(
    data: bytes,
) -> tuple[int | None, int, tuple[MotionState, ...]]:
    track_id: int | None = None
    object_type = 0
    states: list[MotionState] = []

    for field_number, wire_type, value in _iter_protobuf_fields(data):
        if field_number == 1 and wire_type == 0:
            if not isinstance(value, int):
                raise ValueError("Waymo track ID must be a varint")
            track_id = value
            if track_id >= 2**31:
                track_id -= 2**32
        elif field_number == 2 and wire_type == 0:
            if not isinstance(value, int):
                raise ValueError("Waymo object type must be a varint")
            object_type = value
        elif field_number == 3 and wire_type == 2:
            if not isinstance(value, bytes):
                raise ValueError("Waymo state must be length-delimited")
            states.append(_parse_motion_state(value))

    return track_id, object_type, tuple(states)


_TYPE_VEHICLE = 1


def parse_scenario(data: bytes) -> Scenario:
    # Turn one Waymo Scenario record into timestamps and vehicle tracks.
    scenario_id: str | None = None
    timestamps: list[float] = []
    vehicle_tracks: list[tuple[int | None, tuple[MotionState, ...]]] = []
    track_state_counts: list[int] = []

    for field_number, wire_type, value in _iter_protobuf_fields(data):
        if field_number == 1 and wire_type == 1:
            if not isinstance(value, bytes):
                raise ValueError("Waymo timestamp must be fixed64")
            timestamps.append(struct.unpack("<d", value)[0])
        elif field_number == 1 and wire_type == 2:
            if not isinstance(value, bytes):
                raise ValueError("packed Waymo timestamps must be bytes")
            if len(value) % 8:
                raise ValueError("malformed packed Waymo timestamp field")
            timestamps.extend(
                item[0] for item in struct.iter_unpack("<d", value)
            )
        elif field_number == 2 and wire_type == 2:
            if not isinstance(value, bytes):
                raise ValueError("Waymo track must be length-delimited")
            track_id, object_type, states = _parse_track(value)
            track_state_counts.append(len(states))
            if object_type == _TYPE_VEHICLE:
                vehicle_tracks.append((track_id, states))
        elif field_number == 5 and wire_type == 2:
            if not isinstance(value, bytes):
                raise ValueError("Waymo scenario ID must be length-delimited")
            scenario_id = value.decode("utf-8")

    if not scenario_id:
        raise ValueError("Waymo Scenario is missing scenario_id")
    if not timestamps or not all(math.isfinite(t) for t in timestamps):
        raise ValueError(f"{scenario_id}: missing or non-finite timestamps")
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError(f"{scenario_id}: timestamps are not strictly increasing")
    if not track_state_counts:
        raise ValueError(f"{scenario_id}: Scenario has no tracks")

    aligned_frame_count = min(len(timestamps), min(track_state_counts))
    if aligned_frame_count < 2:
        raise ValueError(f"{scenario_id}: fewer than two aligned frames")

    aligned_timestamps = tuple(timestamps[:aligned_frame_count])
    vehicles: list[VehicleTrack] = []
    seen_track_ids: set[int] = set()

    for track_id, states in vehicle_tracks:
        if track_id is None:
            raise ValueError(f"{scenario_id}: vehicle track is missing its ID")
        if track_id in seen_track_ids:
            raise ValueError(f"{scenario_id}: duplicate vehicle track ID {track_id}")
        seen_track_ids.add(track_id)

        aligned_states = states[:aligned_frame_count]
        for frame_index, state in enumerate(aligned_states):
            if state.valid and not state.has_position:
                raise ValueError(
                    f"{scenario_id}: valid vehicle track {track_id} "
                    f"has no finite position at frame {frame_index}"
                )
        vehicles.append(
            VehicleTrack(track_id=track_id, states=aligned_states)
        )

    return Scenario(
        scenario_id=scenario_id,
        timestamps=aligned_timestamps,
        vehicles=tuple(vehicles),
    )


def _masked_crc32c(data: bytes) -> int:
    # TFRecord stores a masked CRC32C value beside each record part.
    crc = google_crc32c.value(data)
    rotated = (crc >> 15) | (crc << 17)
    return (rotated + 0xA282EAD8) & 0xFFFFFFFF


def read_tfrecord_records(path: str | Path) -> Iterator[bytes]:
    # Check each saved record before passing its data along.
    record_path = Path(path)
    file_size = record_path.stat().st_size

    with record_path.open("rb") as source:
        record_index = 0

        while True:
            header = source.read(12)
            if not header:
                return
            if len(header) != 12:
                raise ValueError(
                    f"{record_path.name}: truncated TFRecord header "
                    f"at record {record_index}"
                )

            length_bytes = header[:8]
            expected_length_crc = struct.unpack("<I", header[8:])[0]
            if expected_length_crc != _masked_crc32c(length_bytes):
                raise ValueError(
                    f"{record_path.name}: length CRC32C mismatch "
                    f"at record {record_index}"
                )

            length = struct.unpack("<Q", length_bytes)[0]
            remaining = file_size - source.tell()
            if length + 4 > remaining:
                raise ValueError(
                    f"{record_path.name}: truncated TFRecord payload "
                    f"at record {record_index}"
                )

            payload = source.read(length)
            data_crc_bytes = source.read(4)
            if len(payload) != length or len(data_crc_bytes) != 4:
                raise ValueError(
                    f"{record_path.name}: truncated TFRecord payload "
                    f"at record {record_index}"
                )

            expected_data_crc = struct.unpack("<I", data_crc_bytes)[0]
            if expected_data_crc != _masked_crc32c(payload):
                raise ValueError(
                    f"{record_path.name}: payload CRC32C mismatch "
                    f"at record {record_index}"
                )

            yield payload
            record_index += 1


def read_scenarios(
    paths: Iterable[str | Path],
) -> Iterator[tuple[Path, Scenario]]:
    # Make sure the same Scenario is not read from two shards.
    seen_scenario_ids: set[str] = set()

    for path in paths:
        shard_path = Path(path)
        for payload in read_tfrecord_records(shard_path):
            scenario = parse_scenario(payload)
            if scenario.scenario_id in seen_scenario_ids:
                raise ValueError(
                    f"duplicate scenario_id across shards: "
                    f"{scenario.scenario_id}"
                )
            seen_scenario_ids.add(scenario.scenario_id)
            yield shard_path, scenario