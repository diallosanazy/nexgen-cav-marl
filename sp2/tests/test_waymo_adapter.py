from dataclasses import dataclass

import pytest

from nexgen.waymo_adapter import scenario_to_frames


@dataclass(frozen=True, slots=True)
class StubMotionState:
    has_position: bool
    x: float | None
    y: float | None
    velocity_x: float | None = None
    velocity_y: float | None = None


@dataclass(frozen=True, slots=True)
class StubVehicleTrack:
    track_id: int
    states: tuple[StubMotionState, ...]


@dataclass(frozen=True, slots=True)
class StubScenario:
    scenario_id: str
    timestamps: tuple[float, ...]
    vehicles: tuple[StubVehicleTrack, ...]


def test_scenario_to_frames_converts_time_and_vehicle_state() -> None:
    # The first time becomes zero, and the next time uses milliseconds.
    scenario = StubScenario(
        scenario_id="scene",
        timestamps=(100.0, 100.25),
        vehicles=(
            StubVehicleTrack(
                17,
                (
                    StubMotionState(True, 0.0, 0.0, 2.0, -1.0),
                    StubMotionState(True, 3.0, 4.0),
                ),
            ),
        ),
    )

    frames = scenario_to_frames(scenario)

    assert [frame.sim_time_ms for frame in frames] == [0, 250]
    assert [frame.source_timestamp_s for frame in frames] == [100.0, 100.25]
    assert frames[0].vehicles[0].track_id == "17"
    assert (frames[0].vehicles[0].x_m, frames[0].vehicles[0].y_m) == (0.0, 0.0)
    assert frames[0].vehicles[0].velocity_x_mps == 2.0
    assert frames[1].vehicles[0].x_m == 3.0
    assert frames[1].vehicles[0].velocity_x_mps is None


def test_scenario_to_frames_skips_invalid_positions() -> None:
    # A car without a good position should not be in that frame.
    scenario = StubScenario(
        scenario_id="scene",
        timestamps=(0.0, 0.1),
        vehicles=(
            StubVehicleTrack(
                17,
                (
                    StubMotionState(True, 0.0, 1.0),
                    StubMotionState(False, None, None),
                ),
            ),
        ),
    )

    frames = scenario_to_frames(scenario)

    assert len(frames[0].vehicles) == 1
    assert frames[1].vehicles == ()


def test_scenario_to_frames_rejects_misaligned_track() -> None:
    # Every car needs one state for each timestamp.
    scenario = StubScenario(
        scenario_id="scene",
        timestamps=(0.0, 0.1),
        vehicles=(
            StubVehicleTrack(17, (StubMotionState(True, 1.0, 2.0),)),
        ),
    )

    with pytest.raises(ValueError, match="not aligned"):
        scenario_to_frames(scenario)


def test_scenario_to_frames_rejects_timestamps_collapsing_to_one_ms() -> None:
    # Two times must stay different after we convert them to milliseconds.
    scenario = StubScenario(
        scenario_id="scene",
        timestamps=(10.0, 10.0001),
        vehicles=(),
    )

    with pytest.raises(ValueError, match="milliseconds"):
        scenario_to_frames(scenario)