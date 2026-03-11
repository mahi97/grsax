"""Public API re-exports for grsax.api namespace."""

from grsax.config import make_config, GrsaxConfig
from grsax.physics.state import SimState, BallState, RobotState, RobotCommand
from grsax.physics.engine import make_step_fn
from grsax.physics.world import create_world, reset_world, teleport_ball, teleport_robot
from grsax.envs.centralized import VelocityEnv, WheelEnv, SelfPlayEnv
from grsax.envs.multi_agent import MultiAgentEnv
from grsax.scenarios.registry import get_scenario, list_scenarios, apply_scenario
from grsax.autoref.referee import make_referee_state, referee_step
from grsax.training.ppo import make_ppo_train, PPOConfig
from grsax.training.sac import make_sac_train, SACConfig

__all__ = [
    "make_config", "GrsaxConfig",
    "SimState", "BallState", "RobotState", "RobotCommand",
    "make_step_fn", "create_world", "reset_world", "teleport_ball", "teleport_robot",
    "VelocityEnv", "WheelEnv", "SelfPlayEnv", "MultiAgentEnv",
    "get_scenario", "list_scenarios", "apply_scenario",
    "make_referee_state", "referee_step",
    "make_ppo_train", "PPOConfig", "make_sac_train", "SACConfig",
]
