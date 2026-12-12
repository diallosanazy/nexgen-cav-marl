"""JAX implementation of clipped policy optimization for routing."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from nexgen.local_env import LocalObservation, LocalRoutingEnv

_CHECKPOINT_FORMAT_VERSION = 1


class _AdamState(NamedTuple):
    first_moment: Any
    second_moment: Any
    step: jax.Array


@dataclass(frozen=True, slots=True)
class _StepRecord:
    features: NDArray[np.float32]
    active_agents: NDArray[np.bool_]
    action_mask: NDArray[np.bool_]
    actions: NDArray[np.int64]
    old_log_probabilities: NDArray[np.float32]
    global_state: NDArray[np.float32]
    value: float
    reward: float
    done: bool


def _initialize_mlp(
    key: jax.Array,
    input_size: int,
    hidden_size: int,
    output_size: int,
) -> dict[str, jax.Array]:
    first_key, second_key = jax.random.split(key)
    return {
        "first_weights": (
            jax.random.normal(
                first_key,
                (input_size, hidden_size),
                dtype=jnp.float32,
            )
            * jnp.sqrt(2.0 / input_size)
        ),
        "first_bias": jnp.zeros((hidden_size,), dtype=jnp.float32),
        "second_weights": (
            jax.random.normal(
                second_key,
                (hidden_size, output_size),
                dtype=jnp.float32,
            )
            * jnp.sqrt(2.0 / hidden_size)
        ),
        "second_bias": jnp.zeros((output_size,), dtype=jnp.float32),
    }


def _forward(
    parameters: Mapping[str, jax.Array],
    inputs: jax.Array,
) -> jax.Array:
    hidden = jnp.tanh(
        inputs @ parameters["first_weights"] + parameters["first_bias"]
    )
    return hidden @ parameters["second_weights"] + parameters["second_bias"]


def _empty_adam_state(parameters: Mapping[str, jax.Array]) -> _AdamState:
    zeros = jax.tree_util.tree_map(jnp.zeros_like, parameters)
    return _AdamState(zeros, zeros, jnp.asarray(0, dtype=jnp.int32))


def _checkpoint_json_value(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(
        f"cannot encode {type(value).__name__} in a trainer checkpoint"
    )


def _read_checkpoint(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    with np.load(Path(path), allow_pickle=False) as archive:
        if "metadata" not in archive:
            raise ValueError("checkpoint is missing metadata")
        metadata_value = archive["metadata"]
        if metadata_value.shape != ():
            raise ValueError("checkpoint metadata must be a scalar string")
        try:
            metadata = json.loads(str(metadata_value.item()))
        except json.JSONDecodeError as error:
            raise ValueError("checkpoint metadata is not valid JSON") from error
        if not isinstance(metadata, dict):
            raise ValueError("checkpoint metadata must be a JSON object")
        required_fields = {
            "format_version",
            "observation_size",
            "action_count",
            "centralized_critic",
            "critic_input_size",
            "hidden_size",
            "learning_rate",
            "gamma",
            "gae_lambda",
            "clip_range",
            "entropy_coefficient",
            "update_epochs",
            "batch_size",
            "shuffle_rng_state",
        }
        missing_fields = required_fields - metadata.keys()
        if missing_fields:
            raise ValueError(
                "checkpoint metadata is missing "
                + ", ".join(sorted(missing_fields))
            )
        if metadata["format_version"] != _CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                "unsupported trainer checkpoint format version "
                f"{metadata['format_version']}"
            )
        arrays = {
            name: np.array(archive[name], copy=True)
            for name in archive.files
            if name != "metadata"
        }
    return metadata, arrays


def _adam_update(
    parameters: Mapping[str, jax.Array],
    gradients: Mapping[str, jax.Array],
    state: _AdamState,
    learning_rate: jax.Array,
) -> tuple[dict[str, jax.Array], _AdamState]:
    step = state.step + 1
    first = jax.tree_util.tree_map(
        lambda previous, gradient: 0.9 * previous + 0.1 * gradient,
        state.first_moment,
        gradients,
    )
    second = jax.tree_util.tree_map(
        lambda previous, gradient: 0.999 * previous + 0.001 * jnp.square(gradient),
        state.second_moment,
        gradients,
    )
    first_scale = 1.0 - jnp.power(0.9, step)
    second_scale = 1.0 - jnp.power(0.999, step)
    updated = jax.tree_util.tree_map(
        lambda parameter, first_moment, second_moment: (
            parameter
            - learning_rate
            * (first_moment / first_scale)
            / (jnp.sqrt(second_moment / second_scale) + 1e-8)
        ),
        parameters,
        first,
        second,
    )
    return updated, _AdamState(first, second, step)


def _actor_loss(
    parameters: Mapping[str, jax.Array],
    features: jax.Array,
    action_mask: jax.Array,
    actions: jax.Array,
    old_log_probabilities: jax.Array,
    advantages: jax.Array,
    clip_range: jax.Array,
    entropy_coefficient: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    logits = _forward(parameters, features)
    logits = jnp.where(action_mask, logits, -1e9)
    log_probabilities = jax.nn.log_softmax(logits, axis=-1)
    probabilities = jnp.exp(log_probabilities)
    selected_log_probabilities = jnp.take_along_axis(
        log_probabilities,
        actions[:, None],
        axis=1,
    )[:, 0]
    ratios = jnp.exp(
        selected_log_probabilities - old_log_probabilities
    )
    unclipped = ratios * advantages
    clipped = jnp.clip(
        ratios,
        1.0 - clip_range,
        1.0 + clip_range,
    ) * advantages
    policy_loss = -jnp.mean(jnp.minimum(unclipped, clipped))
    entropy = -jnp.mean(
        jnp.sum(probabilities * log_probabilities, axis=-1)
    )
    return (
        policy_loss - entropy_coefficient * entropy,
        (policy_loss, entropy),
    )


@jax.jit
def _update_actor(
    parameters: Mapping[str, jax.Array],
    optimizer_state: _AdamState,
    features: jax.Array,
    action_mask: jax.Array,
    actions: jax.Array,
    old_log_probabilities: jax.Array,
    advantages: jax.Array,
    learning_rate: jax.Array,
    clip_range: jax.Array,
    entropy_coefficient: jax.Array,
) -> tuple[
    dict[str, jax.Array],
    _AdamState,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    loss_function = lambda values: _actor_loss(
        values,
        features,
        action_mask,
        actions,
        old_log_probabilities,
        advantages,
        clip_range,
        entropy_coefficient,
    )
    (loss, (policy_loss, entropy)), gradients = jax.value_and_grad(
        loss_function,
        has_aux=True,
    )(parameters)
    parameters, optimizer_state = _adam_update(
        parameters,
        gradients,
        optimizer_state,
        learning_rate,
    )
    return parameters, optimizer_state, loss, policy_loss, entropy


@jax.jit
def _update_critic(
    parameters: Mapping[str, jax.Array],
    optimizer_state: _AdamState,
    features: jax.Array,
    returns: jax.Array,
    learning_rate: jax.Array,
) -> tuple[dict[str, jax.Array], _AdamState, jax.Array]:
    def loss_function(values: Mapping[str, jax.Array]) -> jax.Array:
        predictions = _forward(values, features)[:, 0]
        return jnp.mean(jnp.square(predictions - returns))

    loss, gradients = jax.value_and_grad(loss_function)(parameters)
    parameters, optimizer_state = _adam_update(
        parameters,
        gradients,
        optimizer_state,
        learning_rate,
    )
    return parameters, optimizer_state, loss


class PPOTrainer:
    _checkpoint_centralized_critic = False

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        *,
        global_state_size: int | None = None,
        centralized_critic: bool = False,
        hidden_size: int = 64,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        entropy_coefficient: float = 0.01,
        update_epochs: int = 4,
        batch_size: int = 256,
        seed: int = 0,
    ) -> None:
        if observation_size <= 0 or action_count <= 0 or hidden_size <= 0:
            raise ValueError("network sizes must be positive")
        if learning_rate <= 0 or update_epochs <= 0 or batch_size <= 0:
            raise ValueError("learning rate, epochs, and batch size must be positive")
        if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be between 0 and 1")
        if clip_range <= 0 or entropy_coefficient < 0:
            raise ValueError("clip_range must be positive and entropy non-negative")
        if centralized_critic and (
            global_state_size is None or global_state_size <= 0
        ):
            raise ValueError(
                "global_state_size is required for a centralized critic"
            )

        self.observation_size = observation_size
        self.action_count = action_count
        self.hidden_size = hidden_size
        self.centralized_critic = centralized_critic
        self.critic_input_size = (
            global_state_size if centralized_critic else observation_size
        )
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coefficient = entropy_coefficient
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self._random_key = jax.random.PRNGKey(seed)
        self._shuffle_random = np.random.default_rng(seed)

        self._random_key, actor_key, critic_key = jax.random.split(
            self._random_key,
            3,
        )
        self._actor_parameters = _initialize_mlp(
            actor_key,
            observation_size,
            hidden_size,
            action_count,
        )
        self._critic_parameters = _initialize_mlp(
            critic_key,
            int(self.critic_input_size),
            hidden_size,
            1,
        )
        self._actor_optimizer = _empty_adam_state(self._actor_parameters)
        self._critic_optimizer = _empty_adam_state(self._critic_parameters)

    def save_checkpoint(self, path: str | Path) -> None:
        metadata = self._checkpoint_configuration()
        metadata.update(
            {
                "format_version": _CHECKPOINT_FORMAT_VERSION,
                "shuffle_rng_state": self._shuffle_random.bit_generator.state,
            }
        )
        arrays: dict[str, np.ndarray] = {
            "random_key": np.asarray(self._random_key),
            "actor_optimizer_step": np.asarray(self._actor_optimizer.step),
            "critic_optimizer_step": np.asarray(self._critic_optimizer.step),
        }

        def add_mapping(
            prefix: str,
            values: Mapping[str, jax.Array],
        ) -> None:
            for name, value in values.items():
                arrays[f"{prefix}_{name}"] = np.asarray(value)

        add_mapping("actor_parameter", self._actor_parameters)
        add_mapping(
            "actor_optimizer_first_moment",
            self._actor_optimizer.first_moment,
        )
        add_mapping(
            "actor_optimizer_second_moment",
            self._actor_optimizer.second_moment,
        )
        add_mapping("critic_parameter", self._critic_parameters)
        add_mapping(
            "critic_optimizer_first_moment",
            self._critic_optimizer.first_moment,
        )
        add_mapping(
            "critic_optimizer_second_moment",
            self._critic_optimizer.second_moment,
        )

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as checkpoint_file:
            # Keep metadata as JSON and weights as arrays so loading needs no pickle.
            np.savez_compressed(
                checkpoint_file,
                metadata=np.asarray(
                    json.dumps(metadata, default=_checkpoint_json_value)
                ),
                **arrays,
            )

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> Self:
        metadata, arrays = _read_checkpoint(path)
        if metadata["centralized_critic"] is not cls._checkpoint_centralized_critic:
            raise ValueError(
                "checkpoint critic type does not match the trainer class"
            )
        training_options = {
            "hidden_size": metadata["hidden_size"],
            "learning_rate": metadata["learning_rate"],
            "gamma": metadata["gamma"],
            "gae_lambda": metadata["gae_lambda"],
            "clip_range": metadata["clip_range"],
            "entropy_coefficient": metadata["entropy_coefficient"],
            "update_epochs": metadata["update_epochs"],
            "batch_size": metadata["batch_size"],
            "seed": 0,
        }
        if cls._checkpoint_centralized_critic:
            trainer = cls(
                metadata["observation_size"],
                metadata["action_count"],
                global_state_size=metadata["critic_input_size"],
                **training_options,
            )
        else:
            trainer = cls(
                metadata["observation_size"],
                metadata["action_count"],
                **training_options,
            )
        trainer._restore_checkpoint(metadata, arrays)
        return trainer

    def load_checkpoint(self, path: str | Path) -> None:
        metadata, arrays = _read_checkpoint(path)
        self._restore_checkpoint(metadata, arrays)

    def _checkpoint_configuration(self) -> dict[str, Any]:
        return {
            "observation_size": self.observation_size,
            "action_count": self.action_count,
            "centralized_critic": self.centralized_critic,
            "critic_input_size": self.critic_input_size,
            "hidden_size": self.hidden_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "entropy_coefficient": self.entropy_coefficient,
            "update_epochs": self.update_epochs,
            "batch_size": self.batch_size,
        }

    def _restore_checkpoint(
        self,
        metadata: Mapping[str, Any],
        arrays: Mapping[str, NDArray[Any]],
    ) -> None:
        for name, expected in self._checkpoint_configuration().items():
            if metadata[name] != expected:
                raise ValueError(
                    f"checkpoint {name} does not match the trainer"
                )
        if metadata["centralized_critic"] is not self._checkpoint_centralized_critic:
            raise ValueError(
                "checkpoint critic type does not match the trainer class"
            )

        def load_array(
            name: str,
            template: jax.Array,
        ) -> jax.Array:
            if name not in arrays:
                raise ValueError(f"checkpoint is missing array {name}")
            value = arrays[name]
            if value.shape != template.shape:
                raise ValueError(
                    f"checkpoint array {name} has an incompatible shape"
                )
            return jnp.asarray(value, dtype=template.dtype)

        def load_mapping(
            prefix: str,
            template: Mapping[str, jax.Array],
        ) -> dict[str, jax.Array]:
            return {
                name: load_array(f"{prefix}_{name}", value)
                for name, value in template.items()
            }

        actor_parameters = load_mapping(
            "actor_parameter",
            self._actor_parameters,
        )
        critic_parameters = load_mapping(
            "critic_parameter",
            self._critic_parameters,
        )
        actor_first_moment = load_mapping(
            "actor_optimizer_first_moment",
            self._actor_optimizer.first_moment,
        )
        actor_second_moment = load_mapping(
            "actor_optimizer_second_moment",
            self._actor_optimizer.second_moment,
        )
        critic_first_moment = load_mapping(
            "critic_optimizer_first_moment",
            self._critic_optimizer.first_moment,
        )
        critic_second_moment = load_mapping(
            "critic_optimizer_second_moment",
            self._critic_optimizer.second_moment,
        )
        actor_step = load_array(
            "actor_optimizer_step",
            self._actor_optimizer.step,
        )
        critic_step = load_array(
            "critic_optimizer_step",
            self._critic_optimizer.step,
        )
        if int(actor_step) < 0 or int(critic_step) < 0:
            raise ValueError("checkpoint optimizer steps must be non-negative")
        random_key = load_array("random_key", self._random_key)

        shuffle_random = np.random.default_rng()
        try:
            shuffle_random.bit_generator.state = metadata["shuffle_rng_state"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("checkpoint has an invalid shuffle RNG state") from error

        self._actor_parameters = actor_parameters
        self._critic_parameters = critic_parameters
        self._actor_optimizer = _AdamState(
            actor_first_moment,
            actor_second_moment,
            actor_step,
        )
        self._critic_optimizer = _AdamState(
            critic_first_moment,
            critic_second_moment,
            critic_step,
        )
        self._random_key = random_key
        self._shuffle_random = shuffle_random

    def act(
        self,
        observation: LocalObservation,
        deterministic: bool = False,
    ) -> NDArray[np.int64]:
        actions, _ = self._choose_actions(observation, deterministic)
        return actions

    def train_episode(
        self,
        env: LocalRoutingEnv,
        *,
        seed: int | None = None,
    ) -> dict[str, float]:
        observation, info = env.reset(seed=seed)
        records: list[_StepRecord] = []
        done = False

        while not done:
            features = np.asarray(
                observation["agent_features"],
                dtype=np.float32,
            )
            active_agents = np.asarray(
                observation["active_agents"],
                dtype=np.bool_,
            )
            action_mask = np.asarray(
                observation["action_mask"],
                dtype=np.bool_,
            )
            value = self._value(features, active_agents, info)
            actions, log_probabilities = self._choose_actions(observation)
            next_observation, reward, terminated, truncated, next_info = (
                env.step(actions)
            )
            global_state = np.asarray(
                info["global_state"],
                dtype=np.float32,
            )
            records.append(
                _StepRecord(
                    features=features,
                    active_agents=active_agents,
                    action_mask=action_mask,
                    actions=actions,
                    old_log_probabilities=log_probabilities,
                    global_state=global_state,
                    value=value,
                    reward=reward,
                    done=terminated or truncated,
                )
            )
            observation = next_observation
            info = next_info
            done = terminated or truncated

        advantages, returns = self._calculate_advantages(records)
        update_metrics = self._update(records, advantages, returns)
        return {
            "episode_reward": sum(record.reward for record in records),
            "mean_return": float(np.mean(returns)) if len(returns) else 0.0,
            "steps": float(len(records)),
            **update_metrics,
        }

    def train(
        self,
        env: LocalRoutingEnv,
        episodes: int,
        *,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        if episodes <= 0:
            raise ValueError("episodes must be positive")
        return [
            self.train_episode(env, seed=seed + episode)
            for episode in range(episodes)
        ]

    def _choose_actions(
        self,
        observation: LocalObservation,
        deterministic: bool = False,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        features = np.asarray(
            observation["agent_features"],
            dtype=np.float32,
        )
        action_mask = np.asarray(
            observation["action_mask"],
            dtype=np.bool_,
        )
        active_agents = np.asarray(
            observation["active_agents"],
            dtype=np.bool_,
        )
        if features.ndim != 2 or features.shape[1] != self.observation_size:
            raise ValueError("observation feature size does not match the policy")
        if action_mask.shape != (features.shape[0], self.action_count):
            raise ValueError("action mask shape does not match the policy")
        if active_agents.shape != (features.shape[0],):
            raise ValueError("active-agent mask has the wrong shape")

        logits = _forward(
            self._actor_parameters,
            jnp.asarray(features),
        )
        masked_logits = jnp.where(
            jnp.asarray(action_mask),
            logits,
            -1e9,
        )
        if deterministic:
            chosen_actions = jnp.argmax(masked_logits, axis=-1)
        else:
            self._random_key, action_key = jax.random.split(self._random_key)
            chosen_actions = jax.random.categorical(
                action_key,
                masked_logits,
                axis=-1,
            )
        actions = np.asarray(chosen_actions, dtype=np.int64)
        actions[~active_agents] = 0
        log_probabilities = jax.nn.log_softmax(masked_logits, axis=-1)
        selected = np.asarray(log_probabilities)[
            np.arange(len(actions)),
            actions,
        ].astype(np.float32)
        selected[~active_agents] = 0.0
        return actions, selected

    def _value(
        self,
        features: NDArray[np.float32],
        active_agents: NDArray[np.bool_],
        info: Mapping[str, object],
    ) -> float:
        if self.centralized_critic:
            global_state = np.asarray(info["global_state"], dtype=np.float32)
            if global_state.shape != (self.critic_input_size,):
                raise ValueError("global state size does not match the critic")
            inputs = jnp.asarray(global_state[None, :])
            return float(np.asarray(_forward(self._critic_parameters, inputs))[0, 0])
        if not np.any(active_agents):
            return 0.0
        values = np.asarray(
            _forward(self._critic_parameters, jnp.asarray(features))
        )[:, 0]
        return float(np.mean(values[active_agents]))

    def _calculate_advantages(
        self,
        records: list[_StepRecord],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        advantages = np.zeros(len(records), dtype=np.float32)
        returns = np.zeros(len(records), dtype=np.float32)
        next_advantage = 0.0
        next_value = 0.0
        # These records cover one episode, so the final step has no next value.
        for index in range(len(records) - 1, -1, -1):
            record = records[index]
            continuation = 0.0 if record.done else 1.0
            delta = (
                record.reward
                + self.gamma * next_value * continuation
                - record.value
            )
            next_advantage = (
                delta
                + self.gamma
                * self.gae_lambda
                * continuation
                * next_advantage
            )
            advantages[index] = next_advantage
            returns[index] = next_advantage + record.value
            next_value = record.value
        return advantages, returns

    def _update(
        self,
        records: list[_StepRecord],
        advantages: NDArray[np.float32],
        returns: NDArray[np.float32],
    ) -> dict[str, float]:
        actor_features: list[NDArray[np.float32]] = []
        actor_masks: list[NDArray[np.bool_]] = []
        actor_actions: list[NDArray[np.int64]] = []
        actor_log_probabilities: list[NDArray[np.float32]] = []
        actor_advantages: list[NDArray[np.float32]] = []
        critic_features: list[NDArray[np.float32]] = []
        critic_returns: list[NDArray[np.float32]] = []

        # Each active vehicle gets the shared reward from its decision step.
        for index, record in enumerate(records):
            active = record.active_agents
            active_count = int(np.sum(active))
            if active_count:
                actor_features.append(record.features[active])
                actor_masks.append(record.action_mask[active])
                actor_actions.append(record.actions[active])
                actor_log_probabilities.append(
                    record.old_log_probabilities[active]
                )
                actor_advantages.append(
                    np.full(active_count, advantages[index], dtype=np.float32)
                )
            if self.centralized_critic:
                critic_features.append(record.global_state[None, :])
                critic_returns.append(
                    np.array([returns[index]], dtype=np.float32)
                )
            elif active_count:
                critic_features.append(record.features[active])
                critic_returns.append(
                    np.full(active_count, returns[index], dtype=np.float32)
                )

        actor_losses: list[float] = []
        entropies: list[float] = []
        if actor_actions:
            feature_batch = np.concatenate(actor_features)
            mask_batch = np.concatenate(actor_masks)
            action_batch = np.concatenate(actor_actions)
            log_probability_batch = np.concatenate(actor_log_probabilities)
            advantage_batch = np.concatenate(actor_advantages)
            spread = float(np.std(advantage_batch))
            if spread > 1e-8:
                advantage_batch = (
                    advantage_batch - float(np.mean(advantage_batch))
                ) / (spread + 1e-8)
            for _ in range(self.update_epochs):
                indices = self._shuffle_random.permutation(len(action_batch))
                for start in range(0, len(indices), self.batch_size):
                    batch_indices = indices[start : start + self.batch_size]
                    (
                        self._actor_parameters,
                        self._actor_optimizer,
                        _,
                        policy_loss,
                        entropy,
                    ) = _update_actor(
                        self._actor_parameters,
                        self._actor_optimizer,
                        jnp.asarray(feature_batch[batch_indices]),
                        jnp.asarray(mask_batch[batch_indices]),
                        jnp.asarray(action_batch[batch_indices]),
                        jnp.asarray(log_probability_batch[batch_indices]),
                        jnp.asarray(advantage_batch[batch_indices]),
                        jnp.asarray(self.learning_rate, dtype=jnp.float32),
                        jnp.asarray(self.clip_range, dtype=jnp.float32),
                        jnp.asarray(
                            self.entropy_coefficient,
                            dtype=jnp.float32,
                        ),
                    )
                    actor_losses.append(float(policy_loss))
                    entropies.append(float(entropy))

        critic_losses: list[float] = []
        if critic_features:
            feature_batch = np.concatenate(critic_features)
            return_batch = np.concatenate(critic_returns)
            for _ in range(self.update_epochs):
                indices = self._shuffle_random.permutation(len(return_batch))
                for start in range(0, len(indices), self.batch_size):
                    batch_indices = indices[start : start + self.batch_size]
                    (
                        self._critic_parameters,
                        self._critic_optimizer,
                        loss,
                    ) = _update_critic(
                        self._critic_parameters,
                        self._critic_optimizer,
                        jnp.asarray(feature_batch[batch_indices]),
                        jnp.asarray(return_batch[batch_indices]),
                        jnp.asarray(self.learning_rate, dtype=jnp.float32),
                    )
                    critic_losses.append(float(loss))

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "agent_decisions": float(sum(len(batch) for batch in actor_actions)),
        }
