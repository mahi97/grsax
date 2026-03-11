"""Base RL environment — pure-functional Gymnax-style API.

All env functions are pure JAX: no side effects, fully jit/vmap/pmap compatible.
The design follows the Gymnax convention:

    env = GrsaxEnv(cfg)
    params = env.default_params()
    key = jax.random.PRNGKey(0)
    obs, env_state = env.reset(key, params)
    action = policy(obs)
    obs, env_state, reward, done, info = env.step(key, env_state, action, params)

Batched training:
    batched_reset = jax.vmap(env.reset, in_axes=(0, None))
    batched_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import functools
from typing import Any
import chex
import jax
import jax.numpy as jnp

from grsax.config import GrsaxConfig, make_config
from grsax.physics.state import (
    SimState, RobotCommand, make_robot_command, MAX_ROBOTS_PER_TEAM,
)
from grsax.physics.engine import make_step_fn
from grsax.physics.world import reset_world


# ======================================================================
# Environment state (wraps SimState plus env-specific bookkeeping)
# ======================================================================

@chex.dataclass(frozen=True)
class EnvState:
    """Complete environment state — a JAX pytree."""
    sim: SimState
    step_count: jnp.ndarray   # () int32
    score_blue: jnp.ndarray   # () int32
    score_yellow: jnp.ndarray  # () int32
    done: jnp.ndarray          # () bool


@chex.dataclass(frozen=True)
class EnvParams:
    """Environment parameters that can vary without recompilation."""
    max_steps: int = 3000                    # 50s at 60fps
    reward_goal_scored: float = 10.0
    reward_goal_conceded: float = -10.0
    reward_ball_to_goal: float = 0.1
    reward_step: float = -0.001
    goal_width_half: float = 0.5             # detected from config


# ======================================================================
# Observation extraction
# ======================================================================

@functools.partial(jax.jit, static_argnums=(1, 2))
def extract_obs_centralized(
    sim: SimState,
    team: int,
    n_robots: int,
) -> jnp.ndarray:
    """Extract flat observation vector for centralized control.

    State-based observations (no images):
    - Ball: pos_xy(2) + vel_xy(2) + pos_z(1)             = 5
    - Own team (per robot): pos_xy(2) + vel_xy(2) + θ(1) + ω(1) + infrared(1) = 7 × N
    - Opp team (per robot): pos_xy(2) + vel_xy(2) + θ(1) = 5 × N

    Total: 5 + 7*N + 5*N = 5 + 12*N
    """
    blue = sim.blue
    yellow = sim.yellow
    ball = sim.ball

    own = blue if team == 0 else yellow
    opp = yellow if team == 0 else blue

    obs_parts = []

    # Ball
    obs_parts.append(ball.pos[:2])
    obs_parts.append(ball.vel[:2])
    obs_parts.append(ball.pos[2:3])

    # Own team
    for i in range(n_robots):
        obs_parts.append(own.pos[i])
        obs_parts.append(own.vel[i])
        obs_parts.append(own.orientation[i:i+1])
        obs_parts.append(own.ang_vel[i:i+1])
        obs_parts.append(own.infrared[i:i+1].astype(jnp.float32))

    # Opponent team
    for i in range(n_robots):
        obs_parts.append(opp.pos[i])
        obs_parts.append(opp.vel[i])
        obs_parts.append(opp.orientation[i:i+1])

    return jnp.concatenate(obs_parts)


@functools.partial(jax.jit, static_argnums=(1, 3))
def extract_obs_single_robot(
    sim: SimState,
    team: int,
    robot_id: jnp.ndarray,
    n_robots: int,
) -> jnp.ndarray:
    """Extract observation from a single robot's perspective.

    For multi-agent environments. Ego-centric:
    - Ball relative to ego: pos_xy(2) + vel_xy(2)             = 4
    - Ego state: vel_xy(2) + θ(1) + ω(1) + infrared(1)       = 5
    - Teammates relative: (pos_xy(2) + vel_xy(2)) × N         = 4*N  (self zeroed)
    - Opponents relative: (pos_xy(2) + vel_xy(2)) × N          = 4*N

    Total: 4 + 5 + 4*N + 4*N = 9 + 8*N
    """
    own = sim.blue if team == 0 else sim.yellow
    opp = sim.yellow if team == 0 else sim.blue
    ball = sim.ball

    ego_pos = own.pos[robot_id]
    ego_orient = own.orientation[robot_id]

    # Rotation matrix for ego-centric frame
    cos_e = jnp.cos(-ego_orient)
    sin_e = jnp.sin(-ego_orient)

    def to_ego(p):
        d = p - ego_pos
        return jnp.stack([d[0] * cos_e - d[1] * sin_e,
                          d[0] * sin_e + d[1] * cos_e])

    def vel_to_ego(v):
        return jnp.stack([v[0] * cos_e - v[1] * sin_e,
                          v[0] * sin_e + v[1] * cos_e])

    obs_parts = []

    # Ball relative
    obs_parts.append(to_ego(ball.pos[:2]))
    obs_parts.append(vel_to_ego(ball.vel[:2]))

    # Ego state
    obs_parts.append(vel_to_ego(own.vel[robot_id]))
    obs_parts.append(jnp.array([0.0]))  # θ is 0 in ego frame
    obs_parts.append(own.ang_vel[robot_id].reshape(1))
    obs_parts.append(own.infrared[robot_id].astype(jnp.float32).reshape(1))

    # Teammates (including self slot, zeroed when i == robot_id)
    for i in range(n_robots):
        is_self = (i == robot_id)
        rel_pos = jnp.where(is_self, jnp.zeros(2), to_ego(own.pos[i]))
        rel_vel = jnp.where(is_self, jnp.zeros(2), vel_to_ego(own.vel[i]))
        obs_parts.append(rel_pos)
        obs_parts.append(rel_vel)

    # Opponents
    for i in range(n_robots):
        obs_parts.append(to_ego(opp.pos[i]))
        obs_parts.append(vel_to_ego(opp.vel[i]))

    return jnp.concatenate(obs_parts)


# ======================================================================
# Reward computation
# ======================================================================

@functools.partial(jax.jit, static_argnums=(4,))
def compute_goal_reward(
    ball_pos: jnp.ndarray,    # (3,)
    field_half_len: float,
    goal_width_half: float,
    goal_depth: float,
    team: int,                 # 0=blue, 1=yellow
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Check if ball is in either goal.

    Returns:
        (scored_by_team, conceded_by_team) — booleans
    """
    x = ball_pos[0]
    y = ball_pos[1]

    # Opponent goal (positive X for blue, negative X for yellow)
    opp_goal_x = field_half_len if team == 0 else -field_half_len
    own_goal_x = -field_half_len if team == 0 else field_half_len

    in_goal_y = jnp.abs(y) < goal_width_half

    scored = in_goal_y & (
        jnp.where(team == 0, x > field_half_len, x < -field_half_len)
    )
    conceded = in_goal_y & (
        jnp.where(team == 0, x < -field_half_len, x > field_half_len)
    )

    return scored, conceded


@functools.partial(jax.jit, static_argnums=(2,))
def ball_to_goal_reward(
    ball_pos: jnp.ndarray,
    field_half_len: float,
    team: int,
) -> jnp.ndarray:
    """Shaping reward: negative distance from ball to opponent goal center."""
    goal_x = field_half_len if team == 0 else -field_half_len
    dx = ball_pos[0] - goal_x
    dy = ball_pos[1]
    dist = jnp.sqrt(dx ** 2 + dy ** 2)
    return -dist


# ======================================================================
# Action conversion
# ======================================================================

def velocity_action_to_command(
    action: jnp.ndarray,   # (n, 4) per robot: [vx, vy, vw, kick]
    n_robots: int,
    cfg: GrsaxConfig,
) -> RobotCommand:
    """Convert velocity-level action array to RobotCommand.

    Action per robot: [vx, vy, vw, kick_flag]
    - vx, vy, vw: velocity in robot-local frame (already scaled)
    - kick_flag: >0 → flat kick at max speed; <0 → chip kick; 0 → no kick
    """
    cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)

    vx = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(action[:n_robots, 0])
    vy = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(action[:n_robots, 1])
    vw = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(action[:n_robots, 2])

    kick_flag = action[:n_robots, 3]
    kick_speed = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(
        jnp.where(kick_flag > 0.5, cfg.blue_robot.max_linear_kick_speed, 0.0)
    )
    chip_speed = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(
        jnp.where(kick_flag < -0.5, cfg.blue_robot.max_chip_kick_speed, 0.0)
    )
    dribbler = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.bool_).at[:n_robots].set(
        jnp.abs(kick_flag) < 0.5  # dribble when not kicking
    )

    return cmd.replace(
        vx=vx, vy=vy, vw=vw,
        kick_speed=kick_speed,
        chip_speed=chip_speed,
        dribbler_on=dribbler,
    )


def wheel_action_to_command(
    action: jnp.ndarray,   # (n, 5) per robot: [w0, w1, w2, w3, kick]
    n_robots: int,
) -> RobotCommand:
    """Convert wheel-level action array to RobotCommand.

    Action per robot: [wheel0, wheel1, wheel2, wheel3, kick_flag]
    """
    cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)

    ws = jnp.zeros((MAX_ROBOTS_PER_TEAM, 4)).at[:n_robots].set(action[:n_robots, :4])
    use_ws = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.bool_).at[:n_robots].set(True)

    kick_flag = action[:n_robots, 4]
    kick_speed = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(
        jnp.where(kick_flag > 0.5, 8.0, 0.0)
    )
    chip_speed = jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:n_robots].set(
        jnp.where(kick_flag < -0.5, 8.0, 0.0)
    )

    return cmd.replace(
        wheel_speeds=ws,
        use_wheel_speeds=use_ws,
        kick_speed=kick_speed,
        chip_speed=chip_speed,
    )


# ======================================================================
# Base environment class
# ======================================================================

class GrsaxEnv:
    """Base Gymnax-style environment for grsax.

    Pure-functional: all state is external. The class only holds config and
    compiled functions.

    Subclasses override:
        - _obs_fn: observation extraction
        - _reward_fn: reward computation
        - _action_to_commands: action → (blue_cmd, yellow_cmd)
        - _done_fn: termination condition
        - obs_size: observation vector length
        - action_size: action vector length
    """

    def __init__(self, cfg: GrsaxConfig | None = None, team: int = 0):
        if cfg is None:
            cfg = make_config()
        self.cfg = cfg
        self.team = team
        self._step_fn = make_step_fn(cfg)

    def default_params(self) -> EnvParams:
        return EnvParams(
            goal_width_half=jnp.float32(self.cfg.field.goal_width / 2.0),
        )

    @property
    def obs_size(self) -> int:
        n = self.cfg.game.robots_per_team
        return 5 + 7 * n + 5 * n  # centralized obs size

    @property
    def action_size(self) -> int:
        n = self.cfg.game.robots_per_team
        return n * 4  # velocity control: [vx, vy, vw, kick] per robot

    def reset(self, key: jax.Array, params: EnvParams) -> tuple[jnp.ndarray, EnvState]:
        """Reset environment. Returns (obs, env_state)."""
        sim = reset_world(self.cfg, key=key)
        env_state = EnvState(
            sim=sim,
            step_count=jnp.int32(0),
            score_blue=jnp.int32(0),
            score_yellow=jnp.int32(0),
            done=jnp.bool_(False),
        )
        obs = self._obs_fn(env_state, params)
        return obs, env_state

    def step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jnp.ndarray,
        params: EnvParams,
    ) -> tuple[jnp.ndarray, EnvState, jnp.ndarray, jnp.ndarray, dict[str, Any]]:
        """Step environment. Returns (obs, new_state, reward, done, info)."""
        blue_cmd, yellow_cmd = self._action_to_commands(action, state, params)
        new_sim = self._step_fn(state.sim, blue_cmd, yellow_cmd)

        # Check goals
        scored, conceded = compute_goal_reward(
            new_sim.ball.pos,
            self.cfg.field.length / 2.0,
            params.goal_width_half,
            self.cfg.field.goal_depth,
            self.team,
        )

        new_score_blue = state.score_blue + jnp.where(
            (self.team == 0) & scored | (self.team == 1) & conceded, 1, 0
        )
        new_score_yellow = state.score_yellow + jnp.where(
            (self.team == 1) & scored | (self.team == 0) & conceded, 1, 0
        )

        # Reward
        step_reward = params.reward_step
        goal_reward = (
            jnp.where(scored, params.reward_goal_scored, 0.0) +
            jnp.where(conceded, params.reward_goal_conceded, 0.0)
        )
        shaping = params.reward_ball_to_goal * ball_to_goal_reward(
            new_sim.ball.pos, self.cfg.field.length / 2.0, self.team,
        )
        reward = step_reward + goal_reward + shaping

        # Done
        new_step_count = state.step_count + 1
        time_up = new_step_count >= params.max_steps
        done = time_up | scored | conceded

        # Reset on done
        k1, k2 = jax.random.split(key)
        reset_sim = reset_world(self.cfg, key=k1)
        final_sim = jax.tree.map(
            lambda a, b: jnp.where(done, a, b),
            reset_sim, new_sim,
        )

        new_state = EnvState(
            sim=final_sim,
            step_count=jnp.where(done, jnp.int32(0), new_step_count),
            score_blue=jnp.where(done, jnp.int32(0), new_score_blue),
            score_yellow=jnp.where(done, jnp.int32(0), new_score_yellow),
            done=jnp.bool_(False),
        )

        obs = self._obs_fn(new_state, params)

        info = {
            "scored": scored,
            "conceded": conceded,
            "truncated": time_up & ~scored & ~conceded,
            "episode_length": jnp.where(done, new_step_count, jnp.int32(0)),
        }

        return obs, new_state, reward, done, info

    def _obs_fn(self, state: EnvState, params: EnvParams) -> jnp.ndarray:
        """Extract observation. Override in subclasses."""
        return extract_obs_centralized(
            state.sim, self.team, self.cfg.game.robots_per_team,
        )

    def _action_to_commands(
        self,
        action: jnp.ndarray,
        state: EnvState,
        params: EnvParams,
    ) -> tuple[RobotCommand, RobotCommand]:
        """Convert action to commands. Override in subclasses."""
        n = self.cfg.game.robots_per_team
        action_reshaped = action.reshape(n, 4)

        own_cmd = velocity_action_to_command(action_reshaped, n, self.cfg)
        opp_cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)  # opponents do nothing

        if self.team == 0:
            return own_cmd, opp_cmd
        else:
            return opp_cmd, own_cmd
