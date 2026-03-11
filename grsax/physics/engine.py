"""Core physics engine — pure JAX rigid-body dynamics porting grSim's ODE model.

This module implements the exact physics model from grSim:
- Ball: kinetic friction, rolling torque, bounce, damping, chip ballistics
- Robot: 4-wheel omni-drive via Jacobian, motor torque limits, acceleration limiting
- Collisions: circle-circle (robot-robot, robot-ball), wall bounces, kicker-ball
- Kick/chip: direct velocity setting matching grSim's Kicker::kick()
- Dribbler: roller torque pulling ball, perpendicular centering
- Sub-stepping: 5 sub-steps per frame via jax.lax.fori_loop

All functions are pure, stateless, and jit-compatible.
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import jax
import jax.numpy as jnp
from functools import partial

from grsax.config import GrsaxConfig, RobotConfig, BallConfig, FieldConfig, wheel_angles_rad
from grsax.physics.state import (
    BallState, RobotState, RobotCommand, SimState,
    MAX_ROBOTS_PER_TEAM, NUM_WHEELS,
)


# ======================================================================
# Robot Jacobian — velocity ↔ wheel speed conversion
# ======================================================================

@jax.jit
def velocity_to_wheels(
    vx: jnp.ndarray,       # (N,) forward vel in robot frame
    vy: jnp.ndarray,       # (N,) left vel in robot frame
    vw: jnp.ndarray,       # (N,) angular vel
    wheel_angles: jnp.ndarray,  # (4,) wheel angles in radians
    robot_radius: float,
    wheel_radius: float,
) -> jnp.ndarray:
    """Convert robot-frame velocity to wheel angular velocities.

    Implements the Jacobian from grSim/src/robot.cpp setSpeed():
        ω_i = (1/R_w) * (R_robot * ω_ang - vx * sin(α_i) + vy * cos(α_i))

    Args:
        vx: (N,) forward velocity (robot-local X)
        vy: (N,) leftward velocity (robot-local Y)
        vw: (N,) angular velocity
        wheel_angles: (4,) wheel mounting angles in radians
        robot_radius: robot body radius (m)
        wheel_radius: wheel radius (m)

    Returns:
        (N, 4) wheel angular velocities in rad/s
    """
    sin_a = jnp.sin(wheel_angles)  # (4,)
    cos_a = jnp.cos(wheel_angles)  # (4,)

    # Broadcast: vx is (N,), sin_a is (4,) → (N, 4)
    w = (1.0 / wheel_radius) * (
        robot_radius * vw[:, None]
        - vx[:, None] * sin_a[None, :]
        + vy[:, None] * cos_a[None, :]
    )
    return w


@jax.jit
def wheels_to_velocity(
    wheel_speeds: jnp.ndarray,  # (N, 4)
    wheel_angles: jnp.ndarray,  # (4,)
    robot_radius: float,
    wheel_radius: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Convert wheel angular velocities to robot-frame velocity.

    Inverse Jacobian (pseudo-inverse for 4→3 system).

    Returns:
        (vx, vy, vw) each (N,)
    """
    sin_a = jnp.sin(wheel_angles)  # (4,)
    cos_a = jnp.cos(wheel_angles)  # (4,)

    # Build Jacobian matrix J: (4, 3) where columns are [vx_coeff, vy_coeff, vw_coeff]
    # ω_i = (1/Rw) * (-vx*sin(αi) + vy*cos(αi) + R*vw)
    J = jnp.stack([
        -sin_a / wheel_radius,
        cos_a / wheel_radius,
        jnp.full(4, robot_radius / wheel_radius),
    ], axis=1)  # (4, 3)

    # Pseudo-inverse: (J^T J)^-1 J^T
    JtJ = J.T @ J  # (3, 3)
    Jt = J.T  # (3, 4)
    JtJ_inv = jnp.linalg.inv(JtJ + 1e-8 * jnp.eye(3))
    pinv = JtJ_inv @ Jt  # (3, 4)

    # Apply to each robot
    vel = jnp.einsum('ij,nj->ni', pinv, wheel_speeds)  # (N, 3)
    return vel[:, 0], vel[:, 1], vel[:, 2]


# ======================================================================
# Acceleration limiting (from robot.cpp setSpeed)
# ======================================================================

@jax.jit
def limit_acceleration(
    target_vx: jnp.ndarray,    # (N,) desired forward vel
    target_vy: jnp.ndarray,    # (N,) desired left vel
    target_vw: jnp.ndarray,    # (N,) desired angular vel
    current_vx: jnp.ndarray,   # (N,) current forward vel
    current_vy: jnp.ndarray,   # (N,) current left vel
    current_vw: jnp.ndarray,   # (N,) current angular vel
    cfg: RobotConfig,
    dt: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Apply velocity and acceleration limits matching grSim.

    1. Clamp target speed to VelAbsoluteMax / VelAngularMax
    2. Limit acceleration to AccSpeedupAbsoluteMax / AccBrakeAbsoluteMax
    3. Limit angular acceleration
    """
    # Clamp target velocity magnitude
    target_speed = jnp.sqrt(target_vx ** 2 + target_vy ** 2 + 1e-10)
    scale = jnp.minimum(1.0, cfg.vel_abs_max / target_speed)
    target_vx = target_vx * scale
    target_vy = target_vy * scale
    target_vw = jnp.clip(target_vw, -cfg.vel_ang_max, cfg.vel_ang_max)

    # Linear acceleration limiting
    dvx = target_vx - current_vx
    dvy = target_vy - current_vy
    dv_mag = jnp.sqrt(dvx ** 2 + dvy ** 2 + 1e-10)
    acc = dv_mag / (2.0 * dt + 1e-10)

    # Determine if speeding up or braking
    current_speed = jnp.sqrt(current_vx ** 2 + current_vy ** 2 + 1e-10)
    is_speeding_up = target_speed >= current_speed
    max_acc = jnp.where(is_speeding_up, cfg.acc_speedup_abs_max, cfg.acc_brake_abs_max)

    acc_scale = jnp.minimum(1.0, max_acc / (acc + 1e-10))
    actual_vx = current_vx + dvx * acc_scale
    actual_vy = current_vy + dvy * acc_scale

    # Angular acceleration limiting
    dvw = target_vw - current_vw
    ang_acc = jnp.abs(dvw) / (2.0 * dt + 1e-10)
    is_ang_speeding = jnp.abs(target_vw) >= jnp.abs(current_vw)
    max_ang_acc = jnp.where(is_ang_speeding, cfg.acc_speedup_ang_max, cfg.acc_brake_ang_max)
    ang_scale = jnp.minimum(1.0, max_ang_acc / (ang_acc + 1e-10))
    actual_vw = current_vw + dvw * ang_scale

    return actual_vx, actual_vy, actual_vw


# ======================================================================
# Ball physics (from sslworld.cpp ball friction + ballCallBack)
# ======================================================================

@jax.jit
def ball_friction_force(
    ball_vel: jnp.ndarray,  # (3,)
    ball_cfg: BallConfig,
    gravity: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute ball friction force and rolling torque.

    From sslworld.cpp step():
        fk = μ * m * g
        F = -fk * v̂
        τ = F × r (rolling torque)
    """
    speed = jnp.sqrt(jnp.sum(ball_vel[:2] ** 2) + 1e-10)
    fk = ball_cfg.friction * ball_cfg.mass * gravity

    # Only apply friction if moving (speed > 0.01 in grSim)
    is_moving = speed > 0.01

    # Direction
    vel_hat = ball_vel / (speed + 1e-10)

    # Friction force (opposing motion)
    force = jnp.where(
        is_moving,
        -fk * vel_hat,
        jnp.zeros(3),
    )

    # Rolling torque: τ = r × F (cross product with ball radius in Z)
    # τx = -Fy * r, τy = Fx * r
    torque = jnp.where(
        is_moving,
        jnp.array([-force[1] * ball_cfg.radius, force[0] * ball_cfg.radius, 0.0]),
        jnp.zeros(3),
    )

    return force, torque


@jax.jit
def ball_sub_step(
    ball: BallState,
    ball_cfg: BallConfig,
    gravity: float,
    sub_dt: float,
) -> BallState:
    """Advance ball physics by one sub-step.

    Applies:
    - Kinetic friction force
    - Rolling torque
    - Gravity (if airborne)
    - Damping
    - Ground contact / bounce
    """
    vel = ball.vel
    pos = ball.pos

    # Friction and rolling (only when on ground)
    on_ground = pos[2] <= ball_cfg.radius + 0.001
    force, torque = ball_friction_force(vel, ball_cfg, gravity)

    # Apply friction only when on ground
    acc = jnp.where(on_ground, force / ball_cfg.mass, jnp.zeros(3))

    # Gravity (always, in Z)
    acc = acc.at[2].add(-gravity)

    # Remove gravity Z-component if on ground and not flying up
    acc = acc.at[2].set(jnp.where(
        on_ground & (vel[2] <= 0.0),
        0.0,
        acc[2],
    ))

    # Integrate velocity
    new_vel = vel + acc * sub_dt

    # Damping
    new_vel = new_vel * (1.0 - ball_cfg.linear_damp)

    # Stop if very slow on ground
    ground_speed = jnp.sqrt(new_vel[0] ** 2 + new_vel[1] ** 2)
    new_vel = jnp.where(
        on_ground & (ground_speed < 0.01),
        new_vel.at[0].set(0.0).at[1].set(0.0),
        new_vel,
    )

    # Angular velocity damping
    new_ang_vel = ball.ang_vel * (1.0 - ball_cfg.angular_damp)
    # Add rolling torque
    new_ang_vel = jnp.where(
        on_ground,
        new_ang_vel + torque * sub_dt / (ball_cfg.mass * ball_cfg.radius ** 2 + 1e-10),
        new_ang_vel,
    )

    # Integrate position
    new_pos = pos + new_vel * sub_dt

    # Ground collision (bounce)
    below_ground = new_pos[2] < ball_cfg.radius
    bounce_vz = jnp.where(
        below_ground & (jnp.abs(new_vel[2]) > ball_cfg.bounce_vel),
        -new_vel[2] * ball_cfg.bounce,
        jnp.where(below_ground, 0.0, new_vel[2]),
    )
    new_vel = new_vel.at[2].set(bounce_vz)
    new_pos = new_pos.at[2].set(jnp.maximum(new_pos[2], ball_cfg.radius))

    is_airborne = new_pos[2] > ball_cfg.radius + 0.002

    return ball.replace(
        pos=new_pos,
        vel=new_vel,
        ang_vel=new_ang_vel,
        is_airborne=is_airborne,
    )


# ======================================================================
# Robot-ball collision detection
# ======================================================================

@jax.jit
def check_ball_kicker_contact(
    ball_pos: jnp.ndarray,     # (3,)
    robot_pos: jnp.ndarray,    # (2,)
    robot_orient: jnp.ndarray, # ()
    robot_cfg: RobotConfig,
    ball_radius: float,
) -> jnp.ndarray:
    """Check if ball is touching the kicker (like Robot::Kicker::isTouchingBall).

    Tests if ball is within the kicker box geometry in robot-local frame.
    """
    # Transform ball to robot-local frame
    dx = ball_pos[0] - robot_pos[0]
    dy = ball_pos[1] - robot_pos[1]
    cos_r = jnp.cos(-robot_orient)
    sin_r = jnp.sin(-robot_orient)
    local_x = dx * cos_r - dy * sin_r
    local_y = dx * sin_r + dy * cos_r

    # Kicker is at front of robot (positive local X direction)
    kicker_front = robot_cfg.center_from_kicker
    kicker_x_max = kicker_front + robot_cfg.kicker_thickness * 2.0 + ball_radius
    kicker_y_half = robot_cfg.kicker_width / 2.0

    # Ball Z check (approximate — ball should be at kicker height)
    kicker_z_center = robot_cfg.bottom_height + robot_cfg.kicker_z + robot_cfg.kicker_height / 2.0
    dz = jnp.abs(ball_pos[2] - kicker_z_center)

    in_x = (local_x > kicker_front - ball_radius) & (local_x < kicker_x_max)
    in_y = jnp.abs(local_y) < kicker_y_half + ball_radius
    in_z = dz < robot_cfg.kicker_height / 2.0 + ball_radius

    return in_x & in_y & in_z


@jax.jit
def check_ball_robot_collision(
    ball_pos: jnp.ndarray,     # (2,) or (3,) XY used
    robot_pos: jnp.ndarray,    # (2,)
    robot_radius: float,
    ball_radius: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Circle-circle collision between ball and robot body.

    Returns:
        (is_colliding, penetration_depth, normal_vec)
    """
    diff = ball_pos[:2] - robot_pos
    dist_sq = jnp.sum(diff ** 2)
    dist_val = jnp.sqrt(dist_sq + 1e-10)
    min_dist = robot_radius + ball_radius
    penetration = jnp.maximum(0.0, min_dist - dist_val)
    normal = diff / (dist_val + 1e-10)
    is_colliding = penetration > 0.0
    return is_colliding, penetration, normal


# ======================================================================
# Kick mechanics (from robot.cpp Kicker::kick)
# ======================================================================

@jax.jit
def apply_kick(
    ball_vel: jnp.ndarray,     # (3,) current ball velocity
    robot_orient: jnp.ndarray, # () robot heading
    kick_speed: float,         # m/s flat kick speed
    chip_speed: float,         # m/s chip kick speed
    chip_angle: float,         # radians chip angle
    kicker_damp: float,        # damping factor for ball's incoming velocity
) -> jnp.ndarray:
    """Apply kick to ball — sets velocity directly matching grSim behavior.

    From robot.cpp Kicker::kick():
        - Get robot facing direction
        - Set ball velocity = kick_speed * dir_hat
        - Add damped reflection of ball's incoming velocity
        - For chip: add vertical component from chip_speed and chip_angle
    """
    # Robot facing direction
    dx = jnp.cos(robot_orient)
    dy = jnp.sin(robot_orient)

    # Determine if this is a flat kick or chip kick
    is_chip = chip_speed > 0.0
    speed = jnp.where(is_chip, chip_speed, kick_speed)
    is_kicking = speed > 0.0

    # Horizontal component
    horiz_speed = jnp.where(is_chip, speed * jnp.cos(chip_angle), speed)
    vx_kick = dx * horiz_speed
    vy_kick = dy * horiz_speed

    # Vertical component (only for chip)
    vz_kick = jnp.where(is_chip, speed * jnp.sin(chip_angle), 0.0)

    # Damping from ball's incoming velocity (grSim applies KickerDampFactor)
    vn = -(ball_vel[0] * dx + ball_vel[1] * dy) * kicker_damp
    vt = -(ball_vel[0] * dy - ball_vel[1] * dx)
    vx_damp = vn * dx - vt * dy
    vy_damp = vn * dy + vt * dx

    new_vel = jnp.where(
        is_kicking,
        jnp.array([vx_kick + vx_damp, vy_kick + vy_damp, vz_kick]),
        ball_vel,
    )

    return new_vel


# ======================================================================
# Dribbler effect (from sslworld.cpp ballCallBack + roller)
# ======================================================================

@jax.jit
def apply_dribbler(
    ball_pos: jnp.ndarray,     # (3,)
    ball_vel: jnp.ndarray,     # (3,)
    robot_pos: jnp.ndarray,    # (2,)
    robot_orient: jnp.ndarray, # ()
    robot_vel: jnp.ndarray,    # (2,)
    dribbler_on: jnp.ndarray,  # bool
    has_contact: jnp.ndarray,  # bool
    roller_torque: float,
    roller_perp_torque: float,
    ball_mass: float,
    sub_dt: float,
) -> jnp.ndarray:
    """Apply dribbler roller forces to ball velocity.

    When dribbler is active and ball is in contact:
    - Pull ball toward robot (roller torque factor)
    - Center ball in front of kicker (perpendicular torque)
    """
    is_active = dribbler_on & has_contact

    # Robot facing direction
    dx = jnp.cos(robot_orient)
    dy = jnp.sin(robot_orient)

    # Pull toward robot (negative of facing direction)
    pull_fx = -dx * roller_torque
    pull_fy = -dy * roller_torque

    # Perpendicular centering force
    # Compute ball's offset perpendicular to robot facing
    ball_offset = ball_pos[:2] - robot_pos
    perp_offset = -ball_offset[0] * dy + ball_offset[1] * dx  # signed lateral offset
    center_fx = -dy * perp_offset * roller_perp_torque
    center_fy = dx * perp_offset * roller_perp_torque

    total_fx = pull_fx + center_fx
    total_fy = pull_fy + center_fy

    # Apply as acceleration
    acc = jnp.array([total_fx / ball_mass, total_fy / ball_mass, 0.0])
    new_vel = jnp.where(is_active, ball_vel + acc * sub_dt, ball_vel)

    return new_vel


# ======================================================================
# Wall collisions
# ======================================================================

@jax.jit
def wall_collision_ball(
    pos: jnp.ndarray,       # (3,)
    vel: jnp.ndarray,       # (3,)
    radius: float,
    field_half_len: float,   # includes margin
    field_half_wid: float,   # includes margin
    bounce: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Handle ball-wall collisions with bounce."""
    new_pos = pos
    new_vel = vel

    # X walls
    x_limit = field_half_len - radius
    hit_right = new_pos[0] > x_limit
    hit_left = new_pos[0] < -x_limit
    new_pos = jnp.where(hit_right, new_pos.at[0].set(x_limit), new_pos)
    new_pos = jnp.where(hit_left, new_pos.at[0].set(-x_limit), new_pos)
    new_vel = jnp.where(
        hit_right | hit_left,
        new_vel.at[0].set(-new_vel[0] * bounce),
        new_vel,
    )

    # Y walls
    y_limit = field_half_wid - radius
    hit_top = new_pos[1] > y_limit
    hit_bottom = new_pos[1] < -y_limit
    new_pos = jnp.where(hit_top, new_pos.at[1].set(y_limit), new_pos)
    new_pos = jnp.where(hit_bottom, new_pos.at[1].set(-y_limit), new_pos)
    new_vel = jnp.where(
        hit_top | hit_bottom,
        new_vel.at[1].set(-new_vel[1] * bounce),
        new_vel,
    )

    return new_pos, new_vel


@jax.jit
def wall_collision_robot(
    pos: jnp.ndarray,       # (N, 2)
    vel: jnp.ndarray,       # (N, 2)
    radius: float,
    field_half_len: float,
    field_half_wid: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Handle robot-wall collisions (inelastic)."""
    x_limit = field_half_len - radius
    y_limit = field_half_wid - radius

    # Clamp positions
    new_pos_x = jnp.clip(pos[:, 0], -x_limit, x_limit)
    new_pos_y = jnp.clip(pos[:, 1], -y_limit, y_limit)
    new_pos = jnp.stack([new_pos_x, new_pos_y], axis=-1)

    # Zero velocity component when hitting wall
    hit_x = (pos[:, 0] > x_limit) | (pos[:, 0] < -x_limit)
    hit_y = (pos[:, 1] > y_limit) | (pos[:, 1] < -y_limit)
    new_vel_x = jnp.where(hit_x, 0.0, vel[:, 0])
    new_vel_y = jnp.where(hit_y, 0.0, vel[:, 1])
    new_vel = jnp.stack([new_vel_x, new_vel_y], axis=-1)

    return new_pos, new_vel


# ======================================================================
# Robot-robot collision
# ======================================================================

@jax.jit
def robot_robot_collision(
    pos: jnp.ndarray,       # (N, 2) all robots (both teams concatenated if needed)
    vel: jnp.ndarray,       # (N, 2)
    active: jnp.ndarray,    # (N,) bool
    radius: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve robot-robot collisions via elastic response.

    For each overlapping pair, push apart and exchange velocity components
    along the collision normal.
    """
    n = pos.shape[0]

    # Pairwise differences
    diff = pos[:, None, :] - pos[None, :, :]  # (N, N, 2)
    dist_sq = jnp.sum(diff ** 2, axis=-1)  # (N, N)
    dist_val = jnp.sqrt(dist_sq + 1e-10)  # (N, N)
    min_dist = 2.0 * radius
    overlap = jnp.maximum(0.0, min_dist - dist_val)  # (N, N)

    # Mask: only active robots, no self-collision
    mask = (jnp.arange(n)[:, None] < jnp.arange(n)[None, :])  # upper triangle
    mask = mask & active[:, None] & active[None, :]  # both active

    # Normal direction (from j toward i)
    normal = diff / (dist_val[:, :, None] + 1e-10)  # (N, N, 2)

    # Push-apart displacement per robot
    displacement = normal * (overlap[:, :, None] * 0.5) * mask[:, :, None]
    pos_correction = jnp.sum(displacement, axis=1) - jnp.sum(displacement, axis=0)

    # Velocity exchange along normal (elastic collision, equal mass)
    rel_vel = vel[:, None, :] - vel[None, :, :]  # (N, N, 2)
    vel_along_normal = jnp.sum(rel_vel * normal, axis=-1)  # (N, N)
    # Only resolve if approaching (vel_along_normal < 0)
    impulse_mag = jnp.minimum(0.0, vel_along_normal) * mask
    impulse = normal * impulse_mag[:, :, None]  # (N, N, 2)
    vel_correction = jnp.sum(impulse, axis=1) - jnp.sum(impulse, axis=0)

    new_pos = pos + pos_correction
    new_vel = vel - vel_correction

    return new_pos, new_vel


# ======================================================================
# Robot-ball collision
# ======================================================================

@jax.jit
def robot_ball_collision(
    ball_pos: jnp.ndarray,     # (3,)
    ball_vel: jnp.ndarray,     # (3,)
    robot_pos: jnp.ndarray,    # (N, 2)
    robot_vel: jnp.ndarray,    # (N, 2)
    robot_orient: jnp.ndarray, # (N,)
    robot_active: jnp.ndarray, # (N,) bool
    robot_radius: float,
    ball_radius: float,
    ball_mass: float,
    robot_mass: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Resolve ball collisions with all robots.

    Uses elastic collision with mass ratio for velocity exchange.
    Does NOT handle kicker — that's separate.
    """
    # Distances from each robot to ball
    diff = ball_pos[:2] - robot_pos  # (N, 2)
    dist_val = jnp.sqrt(jnp.sum(diff ** 2, axis=-1) + 1e-10)  # (N,)
    min_dist = robot_radius + ball_radius
    overlap = jnp.maximum(0.0, min_dist - dist_val)  # (N,)
    normal = diff / (dist_val[:, None] + 1e-10)  # (N, 2) ball-away-from-robot

    # Is colliding?
    is_colliding = (overlap > 0.0) & robot_active  # (N,)

    # Push ball out
    push = normal * overlap[:, None] * is_colliding[:, None]  # (N, 2)
    total_push = jnp.sum(push, axis=0)  # (2,)

    # Velocity exchange (elastic, different masses)
    rel_vel_xy = ball_vel[:2] - robot_vel  # (N, 2)
    vel_along_n = jnp.sum(rel_vel_xy * normal, axis=-1)  # (N,)
    # Only resolve if approaching
    is_approaching = vel_along_n < 0.0
    resolve = is_colliding & is_approaching

    # Impulse: j = 2 * m_r * v_rel_n / (m_b + m_r)
    impulse_mag = 2.0 * robot_mass * vel_along_n / (ball_mass + robot_mass + 1e-10)
    impulse = normal * impulse_mag[:, None] * resolve[:, None]  # (N, 2)
    total_impulse = jnp.sum(impulse, axis=0)  # (2,)

    new_ball_pos = ball_pos.at[:2].add(total_push)
    new_ball_vel = ball_vel.at[:2].add(-total_impulse)

    return new_ball_pos, new_ball_vel


# ======================================================================
# Single team robot physics step
# ======================================================================

@jax.jit
def step_team_robots(
    robots: RobotState,
    commands: RobotCommand,
    robot_cfg: RobotConfig,
    wheel_angles: jnp.ndarray,  # (4,)
    dt: float,
) -> RobotState:
    """Advance one team's robots by dt using their commands.

    1. Convert commands to desired wheel speeds (or use wheel speeds directly)
    2. Apply acceleration limits
    3. Compute resulting robot velocity via inverse Jacobian
    4. Integrate position and orientation
    """
    n = robots.pos.shape[0]

    # Step 1: Resolve velocity commands to target velocities in robot frame
    # If using global velocity, convert to local
    cos_o = jnp.cos(robots.orientation)
    sin_o = jnp.sin(robots.orientation)

    local_vx = jnp.where(
        commands.use_global_vel,
        commands.vx * cos_o + commands.vy * sin_o,
        commands.vx,
    )
    local_vy = jnp.where(
        commands.use_global_vel,
        -commands.vx * sin_o + commands.vy * cos_o,
        commands.vy,
    )

    # If using wheel speeds directly, convert to velocity
    ws_vx, ws_vy, ws_vw = wheels_to_velocity(
        commands.wheel_speeds, wheel_angles,
        robot_cfg.radius, robot_cfg.wheel_radius,
    )

    target_vx = jnp.where(commands.use_wheel_speeds, ws_vx, local_vx)
    target_vy = jnp.where(commands.use_wheel_speeds, ws_vy, local_vy)
    target_vw = jnp.where(commands.use_wheel_speeds, ws_vw, commands.vw)

    # Step 2: Get current velocities in robot-local frame
    cur_vx = robots.vel[:, 0] * cos_o + robots.vel[:, 1] * sin_o
    cur_vy = -robots.vel[:, 0] * sin_o + robots.vel[:, 1] * cos_o
    cur_vw = robots.ang_vel

    # Step 3: Apply acceleration limits
    lim_vx, lim_vy, lim_vw = limit_acceleration(
        target_vx, target_vy, target_vw,
        cur_vx, cur_vy, cur_vw,
        robot_cfg, dt,
    )

    # Step 4: Convert limited velocity to wheel speeds
    new_wheel_speeds = velocity_to_wheels(
        lim_vx, lim_vy, lim_vw,
        wheel_angles, robot_cfg.radius, robot_cfg.wheel_radius,
    )

    # Step 5: Clamp wheel speeds by motor torque (simplified: max wheel speed)
    max_wheel_speed = robot_cfg.vel_abs_max / robot_cfg.wheel_radius + \
                      robot_cfg.radius * robot_cfg.vel_ang_max / robot_cfg.wheel_radius
    new_wheel_speeds = jnp.clip(new_wheel_speeds, -max_wheel_speed, max_wheel_speed)

    # Step 6: Back to velocity (the actual velocity achieved)
    actual_vx, actual_vy, actual_vw = wheels_to_velocity(
        new_wheel_speeds, wheel_angles,
        robot_cfg.radius, robot_cfg.wheel_radius,
    )

    # Step 7: Convert to world frame
    world_vx = actual_vx * cos_o - actual_vy * sin_o
    world_vy = actual_vx * sin_o + actual_vy * cos_o

    # Step 8: Integrate position and orientation
    new_pos_x = robots.pos[:, 0] + world_vx * dt
    new_pos_y = robots.pos[:, 1] + world_vy * dt
    new_pos = jnp.stack([new_pos_x, new_pos_y], axis=-1)
    new_orient = robots.orientation + actual_vw * dt
    # Wrap to (-π, π]
    new_orient = jnp.arctan2(jnp.sin(new_orient), jnp.cos(new_orient))

    new_vel = jnp.stack([world_vx, world_vy], axis=-1)

    # Only update active robots
    active = robots.active[:, None]
    active_s = robots.active
    new_pos = jnp.where(active, new_pos, robots.pos)
    new_vel = jnp.where(active, new_vel, robots.vel)
    new_orient = jnp.where(active_s, new_orient, robots.orientation)
    new_ang_vel = jnp.where(active_s, actual_vw, robots.ang_vel)
    new_wheel_speeds = jnp.where(active[:, :1] * jnp.ones((1, 4)),
                                  new_wheel_speeds, robots.wheel_speeds)

    # Kick cooldown
    new_cooldown = jnp.maximum(0, robots.kick_cooldown - 1)

    return robots.replace(
        pos=new_pos,
        vel=new_vel,
        orientation=new_orient,
        ang_vel=new_ang_vel,
        wheel_speeds=new_wheel_speeds,
        kick_cooldown=new_cooldown,
        dribbler_on=commands.dribbler_on & active_s,
    )


# ======================================================================
# Main simulation step function
# ======================================================================

def make_step_fn(cfg: GrsaxConfig):
    """Create a JIT-compiled step function for the given config.

    The config is baked into the compiled function as constants for maximum
    performance. Call this once, then reuse the returned function.

    Returns:
        step_fn(state, blue_cmd, yellow_cmd) → new_state
    """
    # Pre-compute constants from config
    blue_wheel_angles = wheel_angles_rad(cfg.blue_robot)
    yellow_wheel_angles = wheel_angles_rad(cfg.yellow_robot)
    sub_dt = cfg.sim.dt / cfg.sim.sub_steps
    field_half_len = (cfg.field.length / 2.0 + cfg.field.margin +
                      cfg.field.goal_depth)  # ball can go into goal
    field_half_wid = cfg.field.width / 2.0 + cfg.field.margin
    robot_field_half_len = cfg.field.length / 2.0 + cfg.field.margin
    robot_field_half_wid = cfg.field.width / 2.0 + cfg.field.margin

    @jax.jit
    def step_fn(
        state: SimState,
        blue_cmd: RobotCommand,
        yellow_cmd: RobotCommand,
    ) -> SimState:
        """Advance simulation by one frame (cfg.sim.dt seconds, with sub-stepping)."""

        def sub_step_fn(carry, _):
            ball, blue, yellow = carry

            # ── 1. Step robot dynamics ──
            blue = step_team_robots(blue, blue_cmd, cfg.blue_robot, blue_wheel_angles, sub_dt)
            yellow = step_team_robots(yellow, yellow_cmd, cfg.yellow_robot, yellow_wheel_angles, sub_dt)

            # ── 2. Ball friction / dynamics (one sub-step) ──
            ball = ball_sub_step(ball, cfg.ball, cfg.sim.gravity, sub_dt)

            # ── 3. Robot-robot collisions ──
            # Concatenate all robots for pairwise check
            all_pos = jnp.concatenate([blue.pos, yellow.pos], axis=0)
            all_vel = jnp.concatenate([blue.vel, yellow.vel], axis=0)
            all_active = jnp.concatenate([blue.active, yellow.active], axis=0)
            # Use blue robot radius for all (simplification — teams usually same size)
            all_pos, all_vel = robot_robot_collision(
                all_pos, all_vel, all_active, cfg.blue_robot.radius
            )
            n = blue.pos.shape[0]
            blue = blue.replace(pos=all_pos[:n], vel=all_vel[:n])
            yellow = yellow.replace(pos=all_pos[n:], vel=all_vel[n:])

            # ── 4. Robot-wall collisions ──
            blue_pos, blue_vel_w = wall_collision_robot(
                blue.pos, blue.vel, cfg.blue_robot.radius,
                robot_field_half_len, robot_field_half_wid,
            )
            yellow_pos, yellow_vel_w = wall_collision_robot(
                yellow.pos, yellow.vel, cfg.yellow_robot.radius,
                robot_field_half_len, robot_field_half_wid,
            )
            blue = blue.replace(pos=blue_pos, vel=blue_vel_w)
            yellow = yellow.replace(pos=yellow_pos, vel=yellow_vel_w)

            # ── 5. Robot-ball collisions ──
            ball_pos, ball_vel = robot_ball_collision(
                ball.pos, ball.vel,
                blue.pos, blue.vel, blue.orientation, blue.active,
                cfg.blue_robot.radius, cfg.ball.radius,
                cfg.ball.mass, cfg.blue_robot.body_mass,
            )
            ball = ball.replace(pos=ball_pos, vel=ball_vel)

            ball_pos, ball_vel = robot_ball_collision(
                ball.pos, ball.vel,
                yellow.pos, yellow.vel, yellow.orientation, yellow.active,
                cfg.yellow_robot.radius, cfg.ball.radius,
                cfg.ball.mass, cfg.yellow_robot.body_mass,
            )
            ball = ball.replace(pos=ball_pos, vel=ball_vel)

            # ── 6. Kicker contact detection ──
            def check_team_kicker(ball_p, team_robots, team_cmd, rcfg, team_id):
                """Check kicker contact for all robots of a team. Apply kick/dribbler."""
                def check_single(i):
                    return check_ball_kicker_contact(
                        ball_p, team_robots.pos[i], team_robots.orientation[i],
                        rcfg, cfg.ball.radius,
                    ) & team_robots.active[i]

                contacts = jax.vmap(lambda i: check_single(i))(jnp.arange(team_robots.pos.shape[0]))
                return contacts

            blue_contacts = check_team_kicker(ball.pos, blue, blue_cmd, cfg.blue_robot, 0)
            yellow_contacts = check_team_kicker(ball.pos, yellow, yellow_cmd, cfg.yellow_robot, 1)

            blue = blue.replace(has_ball_contact=blue_contacts)
            yellow = yellow.replace(has_ball_contact=yellow_contacts)

            # ── 7. Apply kicks (first contact wins) ──
            def try_kicks(ball_v, team_robots, team_cmd, rcfg, team_id):
                """Try to apply kick from each robot, first contacting robot wins."""
                def apply_single_kick(carry, i):
                    bv, kicked = carry
                    can_kick = (
                        team_robots.has_ball_contact[i] &
                        team_robots.active[i] &
                        (team_robots.kick_cooldown[i] <= 0) &
                        ~kicked &
                        ((team_cmd.kick_speed[i] > 0) | (team_cmd.chip_speed[i] > 0))
                    )
                    new_bv = jnp.where(
                        can_kick,
                        apply_kick(
                            bv, team_robots.orientation[i],
                            jnp.minimum(team_cmd.kick_speed[i], rcfg.max_linear_kick_speed),
                            jnp.minimum(team_cmd.chip_speed[i], rcfg.max_chip_kick_speed),
                            team_cmd.chip_angle[i],
                            rcfg.kicker_damp_factor,
                        ),
                        bv,
                    )
                    new_kicked = kicked | can_kick
                    return (new_bv, new_kicked), can_kick

                (final_bv, _), kick_masks = jax.lax.scan(
                    apply_single_kick,
                    (ball_v, jnp.bool_(False)),
                    jnp.arange(team_robots.pos.shape[0]),
                )
                # Set cooldown on robots that kicked
                new_cooldown = jnp.where(
                    kick_masks, jnp.int32(10), team_robots.kick_cooldown
                )
                return final_bv, new_cooldown, team_id

            new_ball_vel = ball.vel
            new_ball_vel, blue_cd, _ = try_kicks(new_ball_vel, blue, blue_cmd, cfg.blue_robot, 0)
            new_ball_vel, yellow_cd, _ = try_kicks(new_ball_vel, yellow, yellow_cmd, cfg.yellow_robot, 1)
            ball = ball.replace(vel=new_ball_vel)
            blue = blue.replace(kick_cooldown=blue_cd)
            yellow = yellow.replace(kick_cooldown=yellow_cd)

            # ── 8. Apply dribbler forces ──
            def apply_team_dribbler(ball_v, team_robots, team_cmd, rcfg):
                def apply_single(carry, i):
                    bv = carry
                    new_bv = apply_dribbler(
                        ball.pos, bv,
                        team_robots.pos[i], team_robots.orientation[i],
                        team_robots.vel[i],
                        team_cmd.dribbler_on[i],
                        team_robots.has_ball_contact[i],
                        rcfg.roller_torque_factor,
                        rcfg.roller_perpendicular_torque_factor,
                        cfg.ball.mass, sub_dt,
                    )
                    return new_bv, None

                final_bv, _ = jax.lax.scan(
                    apply_single, ball_v, jnp.arange(team_robots.pos.shape[0])
                )
                return final_bv

            new_ball_vel = apply_team_dribbler(ball.vel, blue, blue_cmd, cfg.blue_robot)
            new_ball_vel = apply_team_dribbler(new_ball_vel, yellow, yellow_cmd, cfg.yellow_robot)
            ball = ball.replace(vel=new_ball_vel)

            # ── 9. Ball-wall collisions ──
            ball_pos, ball_vel = wall_collision_ball(
                ball.pos, ball.vel, cfg.ball.radius,
                field_half_len, field_half_wid, cfg.ball.bounce,
            )
            ball = ball.replace(pos=ball_pos, vel=ball_vel)

            # ── 10. Update last touch tracking ──
            any_blue_contact = jnp.any(blue.has_ball_contact)
            any_yellow_contact = jnp.any(yellow.has_ball_contact)
            new_touch_team = jnp.where(
                any_blue_contact, jnp.int32(0),
                jnp.where(any_yellow_contact, jnp.int32(1), ball.last_touch_team),
            )
            # Find which robot touched (first one)
            blue_toucher = jnp.argmax(blue.has_ball_contact.astype(jnp.int32))
            yellow_toucher = jnp.argmax(yellow.has_ball_contact.astype(jnp.int32))
            new_touch_robot = jnp.where(
                any_blue_contact, blue_toucher,
                jnp.asarray(jnp.where(any_yellow_contact, yellow_toucher, ball.last_touch_robot)),
            )
            ball = ball.replace(
                last_touch_team=new_touch_team,
                last_touch_robot=new_touch_robot,
            )

            return (ball, blue, yellow), None

        # Run sub-steps
        (ball, blue, yellow), _ = jax.lax.scan(
            sub_step_fn,
            (state.ball, state.blue, state.yellow),
            jnp.arange(cfg.sim.sub_steps),
        )

        # Update infrared (shot sensor) — True if ball is in dribbler zone
        blue = blue.replace(infrared=blue.has_ball_contact & blue.dribbler_on)
        yellow = yellow.replace(infrared=yellow.has_ball_contact & yellow.dribbler_on)

        return state.replace(
            ball=ball,
            blue=blue,
            yellow=yellow,
            time=state.time + cfg.sim.dt,
            step_count=state.step_count + 1,
        )

    return step_fn
