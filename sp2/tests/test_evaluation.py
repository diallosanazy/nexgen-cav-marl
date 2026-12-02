import pytest

from nexgen.evaluation import (
    aodv_policy_factory,
    filter_scenario_frames,
    gpsr_greedy_only_policy_factory,
    learned_policy_factory,
    make_scenario_message_schedule,
    read_message_schedule_csv,
    run_matched_evaluations,
    shortest_path_policy_factory,
)
from nexgen.local_env import LocalRoutingEnv
from nexgen.messages import MessageSchedule, ScheduledMessage
from nexgen.policies.MAPPO import MAPPOTrainer
from nexgen.policies.PPO import PPOTrainer
from nexgen.topology import Topology
from nexgen.waymo import MotionState, Scenario, VehicleTrack


def make_env() -> LocalRoutingEnv:
    def make_topology() -> Topology:
        topology = Topology({}, {}, {}, 1.1)
        topology.apply_positions(
            0,
            {
                "car-a": (0.0, 0.0),
                "car-b": (1.0, 0.0),
                "car-c": (2.0, 0.0),
            },
        )
        return topology

    return LocalRoutingEnv(
        topology_factory=make_topology,
        message_schedule=MessageSchedule(
            [ScheduledMessage(1, "car-a", "car-c", 0, 100, 2)]
        ),
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        episode_duration_ms=100,
        max_agents=3,
        max_ttl_hops=2,
    )


def test_matched_runs_compare_baselines_on_the_same_seeded_schedule() -> None:
    probe_env = make_env()
    observation, info = probe_env.reset(seed=12)
    common = {
        "observation_size": observation["agent_features"].shape[1],
        "action_count": observation["action_mask"].shape[1],
        "hidden_size": 8,
        "seed": 12,
    }
    ppo = PPOTrainer(**common)
    mappo = MAPPOTrainer(
        **common,
        global_state_size=len(info["global_state"]),
    )

    runs = run_matched_evaluations(
        environment_factory=make_env,
        policy_factories={
            "aodv": aodv_policy_factory(
                route_lifetime_ms=200,
                request_timeout_ms=100,
            ),
            "gpsr": gpsr_greedy_only_policy_factory(),
            "mappo": learned_policy_factory(mappo),
            "ppo": learned_policy_factory(ppo),
            "shortest_path": shortest_path_policy_factory(),
        },
        seeds=[12],
    )

    by_method = {run.method: run for run in runs}

    assert set(by_method) == {"aodv", "gpsr", "mappo", "ppo", "shortest_path"}
    assert all(run.seed == 12 for run in runs)
    assert all(run.result.metrics["message_count"] == 1 for run in runs)
    assert all(
        by_method[method].result.metrics["delivered_count"] == 1
        for method in ("aodv", "gpsr", "shortest_path")
    )
    assert by_method["aodv"].result.metrics["control_transmission_attempts"] == 4
    assert by_method["shortest_path"].result.metrics[
        "control_transmission_attempts"
    ] == 0
    assert all(
        run.result.topology_summary["snapshot_count"] == 11
        for run in runs
    )


def test_scenario_frames_keep_only_tracks_valid_for_the_full_episode() -> None:
    scenario = Scenario(
        "sample",
        (100.0, 100.1),
        (
            VehicleTrack(
                11,
                (
                    MotionState(True, 0.0, 0.0),
                    MotionState(True, 1.0, 0.0),
                ),
            ),
            VehicleTrack(
                12,
                (
                    MotionState(True, 0.0, 1.0),
                    MotionState(True, 1.0, 1.0),
                ),
            ),
            VehicleTrack(
                13,
                (
                    MotionState(True, 0.0, 2.0),
                    MotionState(False),
                ),
            ),
        ),
    )

    frames, track_ids = filter_scenario_frames(scenario)

    assert track_ids == ("11", "12")
    assert all(
        {vehicle.track_id for vehicle in frame.vehicles} == set(track_ids)
        for frame in frames
    )
    _, limited_track_ids = filter_scenario_frames(
        scenario,
        max_track_count=1,
    )
    assert limited_track_ids == ("11",)


def test_scenario_message_schedule_is_fixed_and_fits_episode() -> None:
    scenario = Scenario(
        "sample",
        (100.0, 100.1),
        (
            VehicleTrack(
                11,
                (
                    MotionState(True, 0.0, 0.0),
                    MotionState(True, 1.0, 0.0),
                ),
            ),
            VehicleTrack(
                12,
                (
                    MotionState(True, 0.0, 1.0),
                    MotionState(True, 1.0, 1.0),
                ),
            ),
            VehicleTrack(
                13,
                (
                    MotionState(True, 0.0, 2.0),
                    MotionState(False),
                ),
            ),
        ),
    )
    frames, track_ids = filter_scenario_frames(scenario)

    # The third track is incomplete, so only the two complete tracks can be used.
    schedule = make_scenario_message_schedule(
        frames,
        track_ids,
        message_count=1,
        interval_ms=1,
        deadline_duration_ms=100,
        ttl_hops=2,
    )

    assert schedule.messages == (
        ScheduledMessage(0, "11", "12", 0, 100, 2),
    )


def test_message_schedule_csv_reads_fixed_messages(tmp_path) -> None:
    schedule_file = tmp_path / "messages.csv"
    schedule_file.write_text(
        "message_id,source,destination,created_at_ms,deadline_ms,ttl_hops\n"
        "1,car-a,car-c,0,100,2\n",
        encoding="utf-8",
    )

    schedule = read_message_schedule_csv(schedule_file)

    assert schedule.messages == (
        ScheduledMessage(1, "car-a", "car-c", 0, 100, 2),
    )


def test_message_schedule_csv_rejects_missing_columns(tmp_path) -> None:
    schedule_file = tmp_path / "messages.csv"
    schedule_file.write_text("message_id,source\n1,car-a\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing columns"):
        read_message_schedule_csv(schedule_file)
