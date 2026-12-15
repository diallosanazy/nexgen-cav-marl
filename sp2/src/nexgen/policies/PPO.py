# Keep the public PPO import separate from its shared PPO/MAPPO implementation.
from nexgen.policies._ppo_core import PPOTrainer

__all__ = ["PPOTrainer"]