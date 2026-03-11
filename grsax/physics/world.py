"""World management — create, reset, teleport, and step the simulation.

Provides the high-level API that environment code uses to interact with the
engine. Handles default formations, random placement, and convenience wrappers.
"""

# pyright: reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import jax
import jax.numpy as jnp

from grsax.config import GrsaxConfig, make_config, wheel_angles_rad
from grsax.physics.state import (
    BallState, RobotState, RobotCommand, SimState,
    make_ball_state, make_robot_state, make_robot_command, make_sim_state,
    MAX_ROBOTS_PER_TEAM,
)
from grsax.physics.engine import make_step_fn


# ======================================================================
# Default formations
# ======================================================================

def _default_blue_positions(cfg: GrsaxConfig) -> jnp.ndarray:
    """Return default blue team starting positions (N, 2).

    Mirrors grSim: blue team on negative-X side.
    """
    n = cfg.game.robots_per_team
    half_len = cfg.field.length / 2.0

    # Positions spread along the negative X side
    xs = jnp.linspace(-half_len + 0.3, -0.5, n)
    ys = jnp.linspace(-1.0, 1.0, n)
    return jnp.stack([xs, ys], axis=-1)


def _default_yellow_positions(cfg: GrsaxConfig) -> jnp.ndarray:
    """Return default yellow team starting positions (N, 2).

    Yellow on positive-X side.
    """
    n = cfg.game.robots_per_team
    half_len = cfg.field.length / 2.0

    xs = jnp.linspace(0.5, half_len - 0.3, n)
    ys = jnp.linspace(-1.0, 1.0, n)
    return jnp.stack([xs, ys], axis=-1)


def _pad_to_max(arr: jnp.ndarray, max_n: int) -> jnp.ndarray:
    """Pad first axis of array to max_n with zeros."""
    n = arr.shape[0]
    if n >= max_n:
        return arr[:max_n]
    pad_shape = (max_n - n,) + arr.shape[1:]
    return jnp.concatenate([arr, jnp.zeros(pad_shape, dtype=arr.dtype)], axis=0)


def _active_mask(n_active: int, max_n: int) -> jnp.ndarray:
    """Boolean mask: first n_active True, rest False."""
    return jnp.arange(max_n) < n_active


# ======================================================================
# World creation and reset
# ======================================================================

def create_world(cfg: GrsaxConfig | None = None) -> tuple[SimState, GrsaxConfig]:
    """Create a new simulation world with default configuration.

    Returns:
        (initial_state, config) — use config to build the step function.
    """
    if cfg is None:
        cfg = make_config()
    state = reset_world(cfg)
    return state, cfg


def reset_world(
    cfg: GrsaxConfig,
    key: jax.Array | None = None,
    ball_pos: jnp.ndarray | None = None,
    blue_pos: jnp.ndarray | None = None,
    yellow_pos: jnp.ndarray | None = None,
    blue_orient: jnp.ndarray | None = None,
    yellow_orient: jnp.ndarray | None = None,
) -> SimState:
    """Reset world to initial state.

    Args:
        cfg: simulation config
        key: optional PRNG key for random perturbation
        ball_pos: (3,) initial ball position or None for center
        blue_pos: (n, 2) blue positions or None for default
        yellow_pos: (n, 2) yellow positions or None for default
        blue_orient: (n,) blue orientations or None for facing center
        yellow_orient: (n,) yellow orientations or None for facing center
    """
    n = cfg.game.robots_per_team

    # Ball at center
    if ball_pos is None:
        ball_pos = jnp.array([0.0, 0.0, cfg.ball.radius])

    # Default positions
    if blue_pos is None:
        blue_pos = _default_blue_positions(cfg)
    if yellow_pos is None:
        yellow_pos = _default_yellow_positions(cfg)

    # Default orientations (face center)
    if blue_orient is None:
        blue_orient = jnp.zeros(n)
    if yellow_orient is None:
        yellow_orient = jnp.full(n, jnp.pi)

    # Apply random perturbation if key provided
    if key is not None:
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        ball_pos = ball_pos.at[:2].add(jax.random.normal(k1, (2,)) * 0.05)
        blue_pos = blue_pos + jax.random.normal(k2, blue_pos.shape) * 0.05
        yellow_pos = yellow_pos + jax.random.normal(k3, yellow_pos.shape) * 0.05
        blue_orient = blue_orient + jax.random.normal(k4, blue_orient.shape) * 0.02
        yellow_orient = yellow_orient + jax.random.normal(k5, yellow_orient.shape) * 0.02

    # Pad to MAX_ROBOTS_PER_TEAM
    blue_pos_padded = _pad_to_max(blue_pos, MAX_ROBOTS_PER_TEAM)
    yellow_pos_padded = _pad_to_max(yellow_pos, MAX_ROBOTS_PER_TEAM)
    blue_orient_padded = _pad_to_max(blue_orient, MAX_ROBOTS_PER_TEAM)
    yellow_orient_padded = _pad_to_max(yellow_orient, MAX_ROBOTS_PER_TEAM)
    blue_active = _active_mask(n, MAX_ROBOTS_PER_TEAM)
    yellow_active = _active_mask(n, MAX_ROBOTS_PER_TEAM)

    ball = make_ball_state(pos=ball_pos)
    blue = make_robot_state(
        n=MAX_ROBOTS_PER_TEAM,
        pos=blue_pos_padded,
        orientation=blue_orient_padded,
        active=blue_active,
    )
    yellow = make_robot_state(
        n=MAX_ROBOTS_PER_TEAM,
        pos=yellow_pos_padded,
        orientation=yellow_orient_padded,
        active=yellow_active,
    )

    return make_sim_state(ball=ball, blue=blue, yellow=yellow)


# ======================================================================
# Teleportation
# ======================================================================

def teleport_ball(state: SimState, pos: jnp.ndarray, vel: jnp.ndarray | None = None) -> SimState:
    """Teleport ball to position, optionally setting velocity."""
    new_ball = state.ball.replace(pos=pos)
    if vel is not None:
        new_ball = new_ball.replace(vel=vel)
    return state.replace(ball=new_ball)


def teleport_robot(
    state: SimState,
    team: int,       # 0=blue, 1=yellow
    robot_id: int,
    pos: jnp.ndarray,       # (2,)
    orientation: float | None = None,
) -> SimState:
    """Teleport a specific robot to position."""
    if team == 0:
        robots = state.blue
    else:
        robots = state.yellow

    new_pos = robots.pos.at[robot_id].set(pos)
    new_vel = robots.vel.at[robot_id].set(jnp.zeros(2))
    robots = robots.replace(pos=new_pos, vel=new_vel)

    if orientation is not None:
        new_orient = robots.orientation.at[robot_id].set(orientation)
        robots = robots.replace(orientation=new_orient)

    if team == 0:
        return state.replace(blue=robots)
    else:
        return state.replace(yellow=robots)


# ======================================================================
# Convenience step wrapper
# ======================================================================

class World:
    """Stateful wrapper around the pure-functional physics engine.

    Usage:
        world = World(cfg)
        state = world.reset()
        for _ in range(1000):
            state = world.step(state, blue_cmd, yellow_cmd)
    """

    def __init__(self, cfg: GrsaxConfig | None = None):
        if cfg is None:
            cfg = make_config()
        self.cfg = cfg
        self._step_fn = make_step_fn(cfg)

    def reset(self, key: jax.Array | None = None, **kwargs) -> SimState:
        """Reset world and return initial state."""
        return reset_world(self.cfg, key=key, **kwargs)

    def step(self, state: SimState, blue_cmd: RobotCommand, yellow_cmd: RobotCommand) -> SimState:
        """Advance simulation by one frame."""
        return self._step_fn(state, blue_cmd, yellow_cmd)

    @property
    def dt(self) -> float:
        return self.cfg.sim.dt

    @property
    def robots_per_team(self) -> int:
        return self.cfg.game.robots_per_team


# ======================================================================
# Vectorized world (for batched envs)
# ======================================================================

def make_batched_step_fn(cfg: GrsaxConfig):
    """Create a vmap'd step function for batched environments.

    Usage:
        batched_step = make_batched_step_fn(cfg)
        # states shape: each field has batch dimension
        # cmds shape: each field has batch dimension
        new_states = batched_step(states, blue_cmds, yellow_cmds)
    """
    step_fn = make_step_fn(cfg)
    return jax.vmap(step_fn)


# ======================================================================
# Formation presets
# ======================================================================

def kickoff_formation(cfg: GrsaxConfig, team: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return (positions, orientations) for kickoff formation.

    Args:
        team: 0=blue (negative X), 1=yellow (positive X)

    Returns:
        (positions (n, 2), orientations (n,))
    """
    n = cfg.game.robots_per_team
    sign = -1.0 if team == 0 else 1.0
    half_len = cfg.field.length / 2.0

    # GK at goal
    positions = [jnp.array([sign * (half_len - 0.15), 0.0])]
    orientations = [0.0 if team == 0 else jnp.pi]

    # Defenders
    for i in range(min(2, n - 1)):
        y = (-0.5 + i * 1.0)
        positions.append(jnp.array([sign * (half_len - 1.5), y]))
        orientations.append(0.0 if team == 0 else jnp.pi)

    # Midfielders
    for i in range(min(3, max(0, n - 3))):
        y = (-1.0 + i * 1.0)
        positions.append(jnp.array([sign * 2.0, y]))
        orientations.append(0.0 if team == 0 else jnp.pi)

    # Strikers / remaining
    for i in range(max(0, n - 6)):
        y = (-0.5 + i * 1.0)
        positions.append(jnp.array([sign * 0.5, y]))
        orientations.append(0.0 if team == 0 else jnp.pi)

    # Pad / trim
    while len(positions) < n:
        positions.append(jnp.array([sign * 1.0, 0.0]))
        orientations.append(0.0 if team == 0 else jnp.pi)

    pos = jnp.stack(positions[:n], axis=0)
    orient = jnp.array(orientations[:n])
    return pos, orient


def penalty_formation(
    cfg: GrsaxConfig,
    team: int,
    is_kicker_team: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return (positions, orientations) for penalty kick formation.

    Places kicker at penalty mark, GK on goal line, others behind midline.
    """
    n = cfg.game.robots_per_team
    sign = -1.0 if team == 0 else 1.0
    half_len = cfg.field.length / 2.0
    penalty_dist = cfg.field.penalty_point

    positions = []
    orientations = []

    if is_kicker_team:
        # Kicker at penalty mark on opponent side
        opp_sign = -sign
        positions.append(jnp.array([opp_sign * (half_len - penalty_dist), 0.0]))
        orientations.append(0.0 if sign < 0 else jnp.pi)
        # Others behind midline on own side
        for i in range(n - 1):
            y = -2.0 + i * 0.8
            positions.append(jnp.array([sign * 2.0, y]))
            orientations.append(0.0 if team == 0 else jnp.pi)
    else:
        # GK on goal line
        positions.append(jnp.array([sign * (half_len - 0.05), 0.0]))
        orientations.append(0.0 if team == 0 else jnp.pi)
        # Others behind midline on own side
        for i in range(n - 1):
            y = -2.0 + i * 0.8
            positions.append(jnp.array([sign * 2.0, y]))
            orientations.append(0.0 if team == 0 else jnp.pi)

    pos = jnp.stack(positions[:n], axis=0)
    orient = jnp.array(orientations[:n])
    return pos, orient
