import struct
from pathlib import Path

import google_crc32c
import pytest

from nexgen.messages import Message, MessageStatus
from nexgen.sim import MessageSimulator, run_waymo_frames
from nexgen.topology import Topology
from nexgen.waymo import parse_scenario, read_scenarios, read_tfrecord_records
from nexgen.waymo_adapter import scenario_to_frames


# These helpers make small Waymo records for the tests.
def _varint(value: int) -> bytes:
    encoded = bytearray()
    while value > 0x7F:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _field_varint(field_number: int, value: int) -> bytes:
    return _varint(field_number << 3) + _varint(value)


def _field_bytes(field_number: int, value: bytes) -> bytes:
    tag = _varint((field_number << 3) | 2)
    return tag + _varint(len(value)) + value


def _field_fixed64(field_number: int, value: float) -> bytes:
    return _varint((field_number << 3) | 1) + struct.pack("<d", value)


def _field_fixed32(field_number: int, value: float) -> bytes:
    return _varint((field_number << 3) | 5) + struct.pack("<f", value)


def _motion_state(x: float, y: float) -> bytes:
    return b"".join(
        (
            _field_fixed64(2, x),
            _field_fixed64(3, y),
            _field_fixed32(9, 2.0),
            _field_fixed32(10, -1.0),
            _field_varint(11, 1),
        )
    )


def _vehicle_track(
    track_id: int,
    positions: tuple[tuple[float, float], ...],
) -> bytes:
    fields = [_field_varint(1, track_id), _field_varint(2, 1)]
    fields.extend(
        _field_bytes(3, _motion_state(x, y))
        for x, y in positions
    )
    return b"".join(fields)


def _scenario_payload(
    scenario_id: str,
    vehicles: tuple[tuple[int, tuple[tuple[float, float], ...]], ...],
    *,
    packed_timestamps: bool = True,
) -> bytes:
    timestamps = (100.0, 100.1)
    if packed_timestamps:
        timestamp_field = _field_bytes(
            1,
            b"".join(struct.pack("<d", timestamp) for timestamp in timestamps),
        )
    else:
        timestamp_field = b"".join(
            _field_fixed64(1, timestamp) for timestamp in timestamps
        )

    fields = [timestamp_field]
    fields.extend(
        _field_bytes(2, _vehicle_track(track_id, positions))
        for track_id, positions in vehicles
    )
    fields.append(_field_bytes(5, scenario_id.encode("utf-8")))
    return b"".join(fields)


def _masked_crc(data: bytes) -> bytes:
    crc = google_crc32c.value(data)
    rotated = (crc >> 15) | (crc << 17)
    return struct.pack("<I", (rotated + 0xA282EAD8) & 0xFFFFFFFF)


def _tfrecord(payload: bytes) -> bytes:
    length = struct.pack("<Q", len(payload))
    return length + _masked_crc(length) + payload + _masked_crc(payload)


def test_parse_scenario_accepts_unpacked_timestamps() -> None:
    payload = _scenario_payload(
        "scene",
        ((11, ((0.0, 0.0), (1.0, 0.0))),),
        packed_timestamps=False,
    )

    scenario = parse_scenario(payload)

    assert scenario.timestamps == (100.0, 100.1)
    assert scenario.vehicles[0].track_id == 11


def test_waymo_records_flow_through_to_topology(tmp_path: Path) -> None:
    first_scenario = _scenario_payload(
        "scene-one",
        (
            (11, ((0.0, 0.0), (1.0, 0.0))),
            (12, ((3.0, 4.0), (20.0, 20.0))),
        ),
    )
    second_scenario = _scenario_payload(
        "scene-two",
        ((21, ((5.0, 5.0), (6.0, 5.0))),),
    )
    shard = tmp_path / "scenarios.tfrecord"
    shard.write_bytes(_tfrecord(first_scenario) + _tfrecord(second_scenario))

    records = list(read_tfrecord_records(shard))
    scenarios = [scenario for _, scenario in read_scenarios([shard])]

    assert records == [first_scenario, second_scenario]
    assert [scenario.scenario_id for scenario in scenarios] == [
        "scene-one",
        "scene-two",
    ]

    frames = scenario_to_frames(scenarios[0])
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=5.0,
    )

    # The cars start close, then move apart in the next frame.
    assert [frame.sim_time_ms for frame in frames] == [0, 100]
    final_time_ms = run_waymo_frames(topology, frames)

    assert final_time_ms == 100
    assert not topology.has_edge("11", "12")
    assert topology.get_node("11").position == (1.0, 0.0)


def test_waymo_frames_can_deliver_a_message_on_the_network_clock(
    tmp_path: Path,
) -> None:
    payload = _scenario_payload(
        "message-scene",
        (
            (11, ((0.0, 0.0), (1.0, 0.0))),
            (12, ((3.0, 4.0), (20.0, 20.0))),
        ),
    )
    shard = tmp_path / "message-scene.tfrecord"
    shard.write_bytes(_tfrecord(payload))
    _, scenario = next(read_scenarios([shard]))
    frames = scenario_to_frames(scenario)
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=5.0,
    )
    simulator = MessageSimulator(
        topology,
        queue_capacity=2,
        per_hop_loss_probability=0.0,
    )
    message = Message(
        message_id=1,
        source="11",
        destination="12",
        created_at_ms=0,
        deadline_ms=50,
        ttl_hops=1,
    )

    def run_step(time_ms: int, _: Topology) -> None:
        # Send the message on the first frame.
        if time_ms == 0:
            simulator.add_message(message)
            actions = {"11": "12"}
        else:
            actions = {}
        simulator.step(time_ms, actions)

    final_time_ms = run_waymo_frames(topology, frames, run_step)

    assert final_time_ms == 100
    assert message.status is MessageStatus.DELIVERED
    assert message.delivered_at_ms == 10


@pytest.mark.parametrize("checksum", ("length", "payload"))
def test_read_tfrecord_records_rejects_bad_checksum(
    tmp_path: Path,
    checksum: str,
) -> None:
    payload = _scenario_payload(
        "scene",
        ((11, ((0.0, 0.0), (1.0, 0.0))),),
    )
    record = bytearray(_tfrecord(payload))

    # A changed checksum should stop the reader.
    checksum_offset = 8 if checksum == "length" else 12 + len(payload)
    record[checksum_offset] ^= 1
    shard = tmp_path / "bad-checksum.tfrecord"
    shard.write_bytes(record)

    with pytest.raises(ValueError, match="CRC32C mismatch"):
        list(read_tfrecord_records(shard))


@pytest.mark.parametrize("part", ("header", "payload"))
def test_read_tfrecord_records_rejects_truncated_record(
    tmp_path: Path,
    part: str,
) -> None:
    payload = _scenario_payload(
        "scene",
        ((11, ((0.0, 0.0), (1.0, 0.0))),),
    )
    record = _tfrecord(payload)
    truncated = record[:7] if part == "header" else record[:12] + payload[:-1]
    shard = tmp_path / "truncated.tfrecord"
    shard.write_bytes(truncated)

    # A cut-off record should not look like a good one.
    with pytest.raises(ValueError, match="truncated TFRecord"):
        list(read_tfrecord_records(shard))
