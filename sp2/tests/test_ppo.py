import math

import numpy as np
import pytest

from nexgen.local_env import LocalRoutingEnv
from nexgen.messages import MessageSchedule, ScheduledMessage
from nexgen.policies.MAPPO import MAPPOTrainer
from nexgen.policies.PPO import PPOTrainer
from nexgen.topology import Topology


def make_topology() -> Topology:
    topology = Topology(
        _nodes={},
        _edges={},
        _distances={},
        _max_connectivity_range=1.1,
    )
    topology.apply_positions(
        0,
        {
            "car-a": (0.0, 0.0),
            "car-b": (1.0, 0.0),
            "car-c": (2.0, 0.0),
        },
    )
    return topology


def make_env() -> LocalRoutingEnv:
    return LocalRoutingEnv(
        topology_factory=make_topology,
        message_schedule=MessageSchedule(
            [ScheduledMessage(1, "car-a", "car-c", 0, 20, 2)]
        ),
        queue_capacity=2,
        per_hop_loss_probability=0.0,
        episode_duration_ms=20,
        max_agents=3,
    )


def test_ppo_policy_respects_local_action_masks() -> None:
    env = make_env()
    observation, _ = env.reset(seed=4)
    trainer = PPOTrainer(
        observation_size=observation["agent_features"].shape[1],
        action_count=observation["action_mask"].shape[1],
        hidden_size=8,
        seed=4,
    )

    actions = trainer.act(observation)
    selected_masks = observation["action_mask"][
        np.arange(len(actions)),
        actions,
    ]

    assert selected_masks[0] == 1
    assert actions[1:].tolist() == [0, 0]


def test_ppo_and_mappo_train_with_their_expected_critics() -> None:
    env = make_env()
    observation, info = env.reset(seed=5)
    common = {
        "observation_size": observation["agent_features"].shape[1],
        "action_count": observation["action_mask"].shape[1],
        "hidden_size": 8,
        "update_epochs": 1,
        "batch_size": 8,
        "seed": 5,
    }

    ppo = PPOTrainer(**common)
    ppo_weights_before = {
        name: np.asarray(value).copy()
        for name, value in ppo._actor_parameters.items()
    }
    ppo_metrics = ppo.train_episode(env, seed=5)

    mappo = MAPPOTrainer(
        **common,
        global_state_size=len(info["global_state"]),
    )
    mappo_weights_before = {
        name: np.asarray(value).copy()
        for name, value in mappo._actor_parameters.items()
    }
    mappo_metrics = mappo.train_episode(env, seed=5)

    assert not ppo.centralized_critic
    assert mappo.centralized_critic
    assert ppo_metrics["agent_decisions"] > 0
    assert (
        ppo_metrics["agent_decisions"]
        == mappo_metrics["agent_decisions"]
    )
    assert any(
        not np.array_equal(
            ppo_weights_before[name],
            np.asarray(value),
        )
        for name, value in ppo._actor_parameters.items()
    )
    assert any(
        not np.array_equal(
            mappo_weights_before[name],
            np.asarray(value),
        )
        for name, value in mappo._actor_parameters.items()
    )
    assert math.isfinite(ppo_metrics["actor_loss"])
    assert math.isfinite(ppo_metrics["critic_loss"])
    assert math.isfinite(mappo_metrics["actor_loss"])
    assert math.isfinite(mappo_metrics["critic_loss"])


def test_ppo_checkpoint_restores_policy_and_training_state(tmp_path) -> None:
    env = make_env()
    observation, _ = env.reset(seed=12)
    trainer = PPOTrainer(
        observation_size=observation["agent_features"].shape[1],
        action_count=observation["action_mask"].shape[1],
        hidden_size=8,
        update_epochs=1,
        batch_size=8,
        seed=12,
    )
    trainer.train_episode(env, seed=12)

    checkpoint = tmp_path / "ppo_checkpoint.npz"
    trainer.save_checkpoint(checkpoint)
    restored = PPOTrainer.from_checkpoint(checkpoint)

    np.testing.assert_array_equal(
        trainer.act(observation, deterministic=True),
        restored.act(observation, deterministic=True),
    )
    for name in trainer._actor_parameters:
        np.testing.assert_array_equal(
            trainer._actor_parameters[name],
            restored._actor_parameters[name],
        )

        # Matching the next update checks that optimizer and RNG state were restored.
    original_metrics = trainer.train_episode(make_env(), seed=13)
    restored_metrics = restored.train_episode(make_env(), seed=13)
    for name in original_metrics:
        assert math.isclose(
            original_metrics[name],
            restored_metrics[name],
            rel_tol=0.0,
            abs_tol=1e-7,
        )
    for name in trainer._actor_parameters:
        np.testing.assert_array_equal(
            trainer._actor_parameters[name],
            restored._actor_parameters[name],
        )
    for name in trainer._critic_parameters:
        np.testing.assert_array_equal(
            trainer._critic_parameters[name],
            restored._critic_parameters[name],
        )

    incompatible = PPOTrainer(
        observation_size=observation["agent_features"].shape[1],
        action_count=observation["action_mask"].shape[1],
        hidden_size=4,
        update_epochs=1,
        batch_size=8,
        seed=12,
    )
    with pytest.raises(ValueError, match="hidden_size"):
        incompatible.load_checkpoint(checkpoint)


def test_mappo_checkpoint_restores_centralized_critic(tmp_path) -> None:
    env = make_env()
    observation, info = env.reset(seed=14)
    trainer = MAPPOTrainer(
        observation_size=observation["agent_features"].shape[1],
        action_count=observation["action_mask"].shape[1],
        global_state_size=len(info["global_state"]),
        hidden_size=8,
        update_epochs=1,
        batch_size=8,
        seed=14,
    )
    trainer.train_episode(env, seed=14)

    checkpoint = tmp_path / "mappo_checkpoint.npz"
    trainer.save_checkpoint(checkpoint)
    restored = MAPPOTrainer.from_checkpoint(checkpoint)

    assert restored.centralized_critic
    np.testing.assert_array_equal(
        trainer.act(observation, deterministic=True),
        restored.act(observation, deterministic=True),
    )
    for name in trainer._critic_parameters:
        np.testing.assert_array_equal(
            trainer._critic_parameters[name],
            restored._critic_parameters[name],
        )
    with pytest.raises(ValueError, match="critic type"):
        PPOTrainer.from_checkpoint(checkpoint)
