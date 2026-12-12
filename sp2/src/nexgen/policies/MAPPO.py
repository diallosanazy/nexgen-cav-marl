from typing import Any

from nexgen.policies._ppo_core import PPOTrainer


class MAPPOTrainer(PPOTrainer):
    """Share the PPO actor while using a centralized critic."""

    _checkpoint_centralized_critic = True

    def __init__(
        self,
        observation_size: int,
        action_count: int,
        global_state_size: int,
        **training_options: Any,
    ) -> None:
        super().__init__(
            observation_size,
            action_count,
            global_state_size=global_state_size,
            centralized_critic=True,
            **training_options,
        )


__all__ = ["MAPPOTrainer"]