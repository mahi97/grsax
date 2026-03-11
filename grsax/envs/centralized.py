"""Centralized RL environments — full-team control.

API 1.1: WheelEnv — action = wheel speeds per robot
API 1.2: VelocityEnv — action = (vx, vy, vw, kick) per robot
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from grsax.config import GrsaxConfig, make_config
from grsax.physics.state import RobotCommand, make_robot_command, MAX_ROBOTS_PER_TEAM
from grsax.envs.base import (
    GrsaxEnv, EnvState, EnvParams,
    velocity_action_to_command, wheel_action_to_command,
    extract_obs_centralized,
)


class WheelEnv(GrsaxEnv):
    """Centralized wheel-level control environment.

    Action space: (N * 5,) — per robot: [wheel0, wheel1, wheel2, wheel3, kick_flag]
    Observation: centralized state-based
    """

    def __init__(self, cfg: GrsaxConfig | None = None, team: int = 0):
        super().__init__(cfg, team)

    @property
    def action_size(self) -> int:
        return self.cfg.game.robots_per_team * 5

    def _action_to_commands(self, action, state, params):
        n = self.cfg.game.robots_per_team
        action_reshaped = action.reshape(n, 5)
        own_cmd = wheel_action_to_command(action_reshaped, n)
        opp_cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)
        if self.team == 0:
            return own_cmd, opp_cmd
        else:
            return opp_cmd, own_cmd


class VelocityEnv(GrsaxEnv):
    """Centralized velocity-level control environment.

    Action space: (N * 4,) — per robot: [vx, vy, vw, kick_flag]
    Observation: centralized state-based

    This is the default / most common environment.
    """

    def __init__(self, cfg: GrsaxConfig | None = None, team: int = 0):
        super().__init__(cfg, team)

    @property
    def action_size(self) -> int:
        return self.cfg.game.robots_per_team * 4


class SelfPlayEnv(GrsaxEnv):
    """Self-play: both teams controlled by separate action vectors.

    Action space: (2 * N * 4,) — first half = blue, second half = yellow
    Observation: centralized, from blue's perspective (or configurable)
    """

    def __init__(self, cfg: GrsaxConfig | None = None):
        super().__init__(cfg, team=0)

    @property
    def action_size(self) -> int:
        return 2 * self.cfg.game.robots_per_team * 4

    def _action_to_commands(self, action, state, params):
        n = self.cfg.game.robots_per_team
        half = n * 4
        blue_action = action[:half].reshape(n, 4)
        yellow_action = action[half:].reshape(n, 4)
        blue_cmd = velocity_action_to_command(blue_action, n, self.cfg)
        yellow_cmd = velocity_action_to_command(yellow_action, n, self.cfg)
        return blue_cmd, yellow_cmd
