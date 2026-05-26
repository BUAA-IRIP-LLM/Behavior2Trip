from .base import Env as BaseEnv
from .travel import TravelEnv
from .reward_rollout_example import RewardRolloutEnv

__all__ = ['BaseEnv', 'TravelEnv', 'RewardRolloutEnv']

TOOL_ENV_REGISTRY = {
    'base': BaseEnv,
    'travel': TravelEnv,
    'reward_rollout': RewardRolloutEnv
}