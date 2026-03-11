"""Physics state types — JAX pytree-compatible frozen dataclasses.

All simulation state is stored as pure data arrays that can be passed through
jax.jit, jax.vmap, and jax.pmap without issues. No mutable state.

Coordinate system: X along field length, Y along field width, Z up.
Angles in radians. SI units throughout (meters, kg, seconds, radians).
"""

# pyright: reportCallIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import chex
import jax.numpy as jnp


# Maximum robots per team (compile-time constant for array sizing)
MAX_ROBOTS_PER_TEAM = 16
NUM_TEAMS = 2
NUM_WHEELS = 4


@chex.dataclass(frozen=True)
class BallState:
    """Ball rigid-body state.

    All arrays are ()-shaped scalars or (3,)-shaped vectors.
    """
    pos: jnp.ndarray       # (3,) — [x, y, z]
    vel: jnp.ndarray       # (3,) — [vx, vy, vz]
    ang_vel: jnp.ndarray   # (3,) — angular velocity [wx, wy, wz]
    last_touch_team: jnp.ndarray   # () int — 0=blue, 1=yellow, -1=none
    last_touch_robot: jnp.ndarray  # () int — robot id, -1=none
    is_airborne: jnp.ndarray       # () bool — True if ball is above ground


@chex.dataclass(frozen=True)
class RobotState:
    """State of all robots for one team.

    Arrays are (N,) or (N, k) where N = MAX_ROBOTS_PER_TEAM.
    """
    pos: jnp.ndarray           # (N, 2) — [x, y] on field
    z: jnp.ndarray             # (N,) — z position (height)
    vel: jnp.ndarray           # (N, 2) — [vx, vy] m/s, world frame
    orientation: jnp.ndarray   # (N,) — heading angle in radians
    ang_vel: jnp.ndarray       # (N,) — angular velocity rad/s
    wheel_speeds: jnp.ndarray  # (N, 4) — current wheel angular velocities rad/s
    # Action state (last commands applied)
    kick_cooldown: jnp.ndarray     # (N,) — frames until can kick again
    dribbler_on: jnp.ndarray       # (N,) — bool, dribbler active
    has_ball_contact: jnp.ndarray  # (N,) — bool, ball touching kicker
    # Status
    active: jnp.ndarray           # (N,) — bool, robot is on field
    infrared: jnp.ndarray         # (N,) — bool, ball in dribbler (shot sensor)


@chex.dataclass(frozen=True)
class RobotCommand:
    """Per-step commands for all robots of one team.

    These are the *inputs* to the physics engine each step.
    """
    # Velocity commands (robot-local frame)
    use_wheel_speeds: jnp.ndarray  # (N,) bool — True=use wheel speeds, False=use vel cmd
    # Wheel speed mode
    wheel_speeds: jnp.ndarray     # (N, 4) — desired wheel angular velocities rad/s
    # Velocity mode
    vx: jnp.ndarray               # (N,) — forward velocity m/s (robot frame)
    vy: jnp.ndarray               # (N,) — left velocity m/s (robot frame)
    vw: jnp.ndarray               # (N,) — angular velocity rad/s
    # Global velocity mode
    use_global_vel: jnp.ndarray   # (N,) bool — True=vx/vy are global, not local
    # Kick / chip / dribbler
    kick_speed: jnp.ndarray       # (N,) — flat kick speed m/s (0 = no kick)
    chip_speed: jnp.ndarray       # (N,) — chip kick speed m/s (0 = no chip)
    chip_angle: jnp.ndarray       # (N,) — chip angle in radians (default ~45°)
    dribbler_on: jnp.ndarray      # (N,) — bool


@chex.dataclass(frozen=True)
class SimState:
    """Complete simulation state — everything needed to continue the simulation.

    This is the primary pytree passed through jax.jit/vmap/pmap.
    """
    ball: BallState
    blue: RobotState     # Blue team robot states
    yellow: RobotState   # Yellow team robot states
    time: jnp.ndarray    # () — elapsed simulation time in seconds
    step_count: jnp.ndarray  # () int — number of steps taken


# ──────────────────────────────────────────────────────────────────────
# Factory functions
# ──────────────────────────────────────────────────────────────────────

def make_ball_state(
    pos=None,
    vel=None,
) -> BallState:
    """Create a ball state at given position.

    Args:
        pos: (3,) array or tuple, default (0, 0, 0.0215)
        vel: (3,) array or tuple, default (0, 0, 0)
    """
    if pos is None:
        pos = (0.0, 0.0, 0.0215)
    if vel is None:
        vel = (0.0, 0.0, 0.0)
    return BallState(
        pos=jnp.asarray(pos, dtype=jnp.float32).reshape(3),
        vel=jnp.asarray(vel, dtype=jnp.float32).reshape(3),
        ang_vel=jnp.zeros(3, dtype=jnp.float32),
        last_touch_team=jnp.int32(-1),
        last_touch_robot=jnp.int32(-1),
        is_airborne=jnp.bool_(False),
    )


def make_robot_state(
    n: int = MAX_ROBOTS_PER_TEAM,
    active_count: int = 11,
    pos: jnp.ndarray | None = None,
    orientation: jnp.ndarray | None = None,
    active: jnp.ndarray | None = None,
) -> RobotState:
    """Create default robot state for one team.

    Args:
        n: total slots (usually MAX_ROBOTS_PER_TEAM)
        active_count: number of active robots (used if active is None)
        pos: (n, 2) positions, defaults to zeros
        orientation: (n,) orientations, defaults to zeros
        active: (n,) bool mask, defaults to first active_count True
    """
    if pos is None:
        pos = jnp.zeros((n, 2), dtype=jnp.float32)
    else:
        pos = jnp.asarray(pos, dtype=jnp.float32)
    if orientation is None:
        orientation = jnp.zeros(n, dtype=jnp.float32)
    else:
        orientation = jnp.asarray(orientation, dtype=jnp.float32)
    if active is None:
        active = jnp.arange(n) < active_count
    else:
        active = jnp.asarray(active, dtype=jnp.bool_)
    return RobotState(
        pos=pos,
        z=jnp.zeros(n, dtype=jnp.float32),
        vel=jnp.zeros((n, 2), dtype=jnp.float32),
        orientation=orientation,
        ang_vel=jnp.zeros(n, dtype=jnp.float32),
        wheel_speeds=jnp.zeros((n, NUM_WHEELS), dtype=jnp.float32),
        kick_cooldown=jnp.zeros(n, dtype=jnp.int32),
        dribbler_on=jnp.zeros(n, dtype=jnp.bool_),
        has_ball_contact=jnp.zeros(n, dtype=jnp.bool_),
        active=active,
        infrared=jnp.zeros(n, dtype=jnp.bool_),
    )


def make_robot_command(n: int = MAX_ROBOTS_PER_TEAM) -> RobotCommand:
    """Create zero robot commands (all stopped)."""
    return RobotCommand(
        use_wheel_speeds=jnp.zeros(n, dtype=jnp.bool_),
        wheel_speeds=jnp.zeros((n, NUM_WHEELS), dtype=jnp.float32),
        vx=jnp.zeros(n, dtype=jnp.float32),
        vy=jnp.zeros(n, dtype=jnp.float32),
        vw=jnp.zeros(n, dtype=jnp.float32),
        use_global_vel=jnp.zeros(n, dtype=jnp.bool_),
        kick_speed=jnp.zeros(n, dtype=jnp.float32),
        chip_speed=jnp.zeros(n, dtype=jnp.float32),
        chip_angle=jnp.full(n, 0.7854, dtype=jnp.float32),  # ~45 degrees default
        dribbler_on=jnp.zeros(n, dtype=jnp.bool_),
    )


def make_sim_state(
    n: int = MAX_ROBOTS_PER_TEAM,
    active_blue: int = 11,
    active_yellow: int = 11,
    ball: BallState | None = None,
    blue: RobotState | None = None,
    yellow: RobotState | None = None,
) -> SimState:
    """Create initial simulation state.

    If ball/blue/yellow are provided, they are used directly.
    Otherwise defaults are created.
    """
    if ball is None:
        ball = make_ball_state()
    if blue is None:
        blue = make_robot_state(n, active_blue)
    if yellow is None:
        yellow = make_robot_state(n, active_yellow)
    return SimState(
        ball=ball,
        blue=blue,
        yellow=yellow,
        time=jnp.float32(0.0),
        step_count=jnp.int32(0),
    )
