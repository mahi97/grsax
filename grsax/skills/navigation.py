"""Navigation — pure JAX bang-bang optimal trajectory generation.

Ported from legacy-ssl/navigation.cpp. Implements:
- Bang-bang path properties (switching times)
- Time-optimal trajectory evaluation
- Fast path generation
- Proportional gain near-target control
- Full navigation state machine

All functions are pure, JIT-compatible, and vmap-friendly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from functools import partial


# ======================================================================
# Constants
# ======================================================================

MAX_ACCEL = 4.0       # m/s²
MAX_VELOCITY = 4.0    # m/s
NAV_DT = 0.019        # s (navigation timestep ≈ 50Hz)
DELAY_TIME = 0.05     # s (communication delay compensation)
NEAR_THRESHOLD = 0.7  # m (distance below which P-control is used)
P_GAIN_NEAR = 3.0     # proportional gain when near target
MAX_TRAJ_STEPS = 200  # max waypoints per trajectory (reduced from 1000 for JAX)


# ======================================================================
# Bang-bang path properties
# ======================================================================

@jax.jit
def bang_bang_path_properties(
    z0: float,   # initial position (normalized)
    zf: float,   # final position (normalized)
    vz0: float,  # initial velocity (normalized)
    ubar: float, # max control effort
) -> tuple[float, float, float, float]:
    """Compute bang-bang switching times and control direction.

    From navigation.cpp bangBangPathProperties():
        c = z0 - zf + vz0
        u = ubar * sgn(vz0/ubar - sgn(c)*(exp(|c/ubar|) - 1))
        t2 = ln(1 + sqrt(1 + exp(c/u)*(vz0/u - 1)))
        t1 = t2 - c/u
        tf = t1 + t2

    Returns:
        (t1, t2, tf, u) — switching time, second phase time, total time, control
    """
    c = z0 - zf + vz0

    # Control direction
    c_sign = jnp.sign(c + 1e-10)
    inner = vz0 / (ubar + 1e-10) - c_sign * (jnp.exp(jnp.clip(jnp.abs(c / (ubar + 1e-10)), -20, 20)) - 1.0)
    u = ubar * jnp.sign(inner + 1e-10)

    # Switching times
    c_over_u = c / (u + 1e-10)
    exp_cu = jnp.exp(jnp.clip(c_over_u, -20, 20))
    vz0_over_u = vz0 / (u + 1e-10)

    discriminant = 1.0 + exp_cu * (vz0_over_u - 1.0)
    discriminant = jnp.maximum(discriminant, 0.0)

    t2 = jnp.log(1.0 + jnp.sqrt(discriminant))
    t1 = t2 - c_over_u
    tf = t1 + t2

    # Ensure non-negative times
    t1 = jnp.maximum(t1, 0.0)
    t2 = jnp.maximum(t2, 0.0)
    tf = jnp.maximum(tf, 0.0)

    return t1, t2, tf, u


@jax.jit
def bang_bang_step(
    t: float,    # current time
    z0: float,   # initial position
    vz0: float,  # initial velocity
    zf: float,   # final position
    t1: float,   # switching time
    tf: float,   # total time
    u: float,    # control
) -> tuple[float, float]:
    """Evaluate bang-bang trajectory at time t.

    Returns (position, velocity) at time t.
    """
    # Phase 1: t <= t1
    z_p1 = u * (t - 1.0) + jnp.exp(-t) * (u - vz0) + z0 + vz0
    v_p1 = u * (1.0 - jnp.exp(-t)) + vz0 * jnp.exp(-t)

    # Phase 2: t1 < t <= tf
    z_p2 = -u * (1.0 - t + tf - jnp.exp(-t) * jnp.exp(tf)) + zf
    v_p2 = -u * (1.0 - jnp.exp(tf - t))

    # Phase 3: t > tf
    z_p3 = zf
    v_p3 = 0.0

    z = jnp.where(t <= t1, z_p1, jnp.where(t <= tf, z_p2, z_p3))
    v = jnp.where(t <= t1, v_p1, jnp.where(t <= tf, v_p2, v_p3))

    return z, v


# ======================================================================
# Fast path generation (2D)
# ======================================================================

@partial(jax.jit, static_argnums=(6,))
def fast_path_2d(
    pos: jnp.ndarray,    # (2,) current position
    vel: jnp.ndarray,    # (2,) current velocity
    target: jnp.ndarray, # (2,) target position
    max_accel: float,
    max_vel: float,
    dt: float,
    n_steps: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Generate time-optimal 2D trajectory using bang-bang control.

    Returns:
        positions: (n_steps, 2)
        velocities: (n_steps, 2)
    """
    # Nondimensionalize
    d_scale = max_vel ** 2 / max_accel
    t_scale = max_vel / max_accel

    dx = (target[0] - pos[0]) / d_scale
    dy = (target[1] - pos[1]) / d_scale
    vx0 = vel[0] / max_vel
    vy0 = vel[1] / max_vel

    # Compute bang-bang for X and Y independently
    t1x, t2x, tfx, ux = bang_bang_path_properties(0.0, dx, vx0, 1.0)
    t1y, t2y, tfy, uy = bang_bang_path_properties(0.0, dy, vy0, 1.0)

    # Total time = max of both axes
    tf = jnp.maximum(tfx, tfy)

    # Generate trajectory
    times = jnp.linspace(0.0, tf, n_steps) / t_scale  # normalized times

    def eval_step(t_norm):
        zx, vzx = bang_bang_step(t_norm, 0.0, vx0, dx, t1x, tfx, ux)
        zy, vzy = bang_bang_step(t_norm, 0.0, vy0, dy, t1y, tfy, uy)
        return jnp.array([zx, zy]), jnp.array([vzx, vzy])

    positions, velocities = jax.vmap(eval_step)(times * t_scale)

    # Re-dimensionalize
    positions = positions * d_scale + pos[None, :]
    velocities = velocities * max_vel

    return positions, velocities


# ======================================================================
# Navigation command generation
# ======================================================================

@jax.jit
def navigate_to_point(
    pos: jnp.ndarray,      # (2,) current position
    vel: jnp.ndarray,      # (2,) current velocity
    orient: float,          # current orientation
    target_pos: jnp.ndarray,  # (2,) target position
    target_orient: float,   # target orientation
    max_vel: float,
    max_accel: float,
) -> tuple[jnp.ndarray, float]:
    """Compute velocity command to navigate to a target point.

    Uses proportional control when near target, bang-bang far away.

    Returns:
        (vel_cmd_xy (2,), angular_vel_cmd)
    """
    diff = target_pos - pos
    dist = jnp.sqrt(jnp.sum(diff ** 2) + 1e-10)

    # Near target: proportional control
    near_vel = P_GAIN_NEAR * diff
    near_speed = jnp.sqrt(jnp.sum(near_vel ** 2) + 1e-10)
    near_vel = jnp.where(
        near_speed > max_vel,
        near_vel * max_vel / near_speed,
        near_vel,
    )

    # Far from target: bang-bang max speed toward target
    direction = diff / (dist + 1e-10)
    # Acceleration-limited velocity change
    desired_vel = direction * jnp.minimum(dist * 3.0, max_vel)
    dv = desired_vel - vel
    dv_mag = jnp.sqrt(jnp.sum(dv ** 2) + 1e-10)
    max_dv = max_accel * NAV_DT
    dv = jnp.where(dv_mag > max_dv, dv * max_dv / dv_mag, dv)
    far_vel = vel + dv

    # Select based on distance
    vel_cmd = jnp.where(dist < NEAR_THRESHOLD, near_vel, far_vel)

    # Angular velocity: P-control to target orientation
    angle_diff = jnp.arctan2(
        jnp.sin(target_orient - orient),
        jnp.cos(target_orient - orient),
    )
    ang_vel = 4.0 * angle_diff  # P-gain = 4.0

    return vel_cmd, ang_vel


@jax.jit
def navigate_to_point_with_approach(
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    orient: float,
    target_pos: jnp.ndarray,
    target_orient: float,
    approach_angle: float,
    max_vel: float,
    max_accel: float,
) -> tuple[jnp.ndarray, float]:
    """Navigate to target with specific approach angle.

    Computes an intermediate waypoint offset from target along the approach
    direction, then navigates to the waypoint first when far away.
    """
    diff = target_pos - pos
    dist = jnp.sqrt(jnp.sum(diff ** 2) + 1e-10)

    # Offset point (approach from behind target)
    offset_dist = jnp.minimum(dist * 0.5, 0.5)  # max 0.5m offset
    approach_dir = jnp.array([jnp.cos(approach_angle + jnp.pi),
                              jnp.sin(approach_angle + jnp.pi)])
    waypoint = target_pos + approach_dir * offset_dist

    # Use waypoint when far, direct when near
    nav_target = jnp.where(dist > 0.3, waypoint, target_pos)

    return navigate_to_point(
        pos, vel, orient, nav_target, target_orient, max_vel, max_accel,
    )
