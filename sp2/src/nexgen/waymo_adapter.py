"""Normalize Waymo motion records for the V2V simulator."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class VehicleRecord:
    track_id: str
    x_m: float
    y_m: float
    velocity_x_mps: float | None = None
    velocity_y_mps: float | None = None


@dataclass(frozen=True, slots=True)
class WaymoFrame:
    scenario_id: str
    source_timestamp_s: float
    sim_time_ms: int
    vehicles: tuple[VehicleRecord, ...]


class _MotionStateLike(Protocol):
    has_position: bool
    x: float | None
    y: float | None
    velocity_x: float | None
    velocity_y: float | None


class _VehicleTrackLike(Protocol):
    track_id: int
    states: tuple[_MotionStateLike, ...]


class _ScenarioLike(Protocol):
    scenario_id: str
    timestamps: tuple[float, ...]
    vehicles: tuple[_VehicleTrackLike, ...]


def scenario_to_frames(scenario: _ScenarioLike) -> tuple[WaymoFrame, ...]:
    if not scenario.timestamps:
        raise ValueError(f"{scenario.scenario_id}: Scenario has no timestamps.")

    frame_count = len(scenario.timestamps)
    for track in scenario.vehicles:
        if len(track.states) != frame_count:
            raise ValueError(
                f"{scenario.scenario_id}: vehicle track {track.track_id} "
                "is not aligned with the timestamps"
            )

    # Start the simulator clock at the first time in this scenario.
    start_timestamp_s = scenario.timestamps[0]
    frames: list[WaymoFrame] = []

    for frame_index, source_timestamp_s in enumerate(scenario.timestamps):
        sim_time_ms = round(
            (source_timestamp_s - start_timestamp_s) * 1_000
        )
        if frames and sim_time_ms <= frames[-1].sim_time_ms:
            raise ValueError(
                f"{scenario.scenario_id}: timestamps do not produce "
                "increasing simulator times in milliseconds"
            )

        vehicles: list[VehicleRecord] = []
        for track in scenario.vehicles:
            state = track.states[frame_index]
            # Leave out cars that do not have a good position yet.
            if (
                not state.has_position
                or state.x is None
                or state.y is None
            ):
                continue

            vehicles.append(
                VehicleRecord(
                    # Use this vehicle track's ID within the current scenario.
                    track_id=str(track.track_id),
                    x_m=state.x,
                    y_m=state.y,
                    velocity_x_mps=state.velocity_x,
                    velocity_y_mps=state.velocity_y,
                )
            )

        frames.append(
            WaymoFrame(
                scenario_id=scenario.scenario_id,
                source_timestamp_s=source_timestamp_s,
                sim_time_ms=sim_time_ms,
                vehicles=tuple(vehicles),
            )
        )

    return tuple(frames)