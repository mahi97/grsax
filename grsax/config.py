"""Configuration system for grsax — all simulation parameters as frozen JAX-friendly dataclasses.

Every parameter is ported from grSim's configwidget.cpp and robot .ini files with exact default values.
Configs are immutable (frozen dataclasses) so they can be passed through JAX transformations.
Use `config.replace(...)` to create modified copies.
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import chex
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Field geometry
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class FieldConfig:
    """SSL field geometry. Defaults are Division A."""
    line_width: float = 0.010
    length: float = 12.0       # m, field length along X axis
    width: float = 9.0         # m, field width along Y axis
    center_radius: float = 0.5 # m, center circle radius
    free_kick_dist: float = 0.7  # from defense area
    penalty_width: float = 3.6   # defense area width
    penalty_depth: float = 1.8   # defense area depth
    penalty_point: float = 8.0   # penalty spot distance from center along X
    margin: float = 0.3          # margin around field
    referee_margin: float = 0.0
    wall_thickness: float = 0.05
    goal_thickness: float = 0.02
    goal_depth: float = 0.18
    goal_width: float = 1.8
    goal_height: float = 0.16


DIV_A_FIELD = FieldConfig()

DIV_B_FIELD = FieldConfig(
    length=9.0,
    width=6.0,
    penalty_width=2.0,
    penalty_depth=1.0,
    penalty_point=6.0,
    goal_width=1.0,
)

# ---------------------------------------------------------------------------
# Robot geometry and physics
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class RobotConfig:
    """Physical robot parameters. Defaults from Parsian.ini."""
    # Geometry (meters, degrees for angles)
    center_from_kicker: float = 0.073
    radius: float = 0.09
    height: float = 0.147
    bottom_height: float = 0.02
    kicker_z: float = 0.005
    kicker_thickness: float = 0.005
    kicker_width: float = 0.08
    kicker_height: float = 0.04
    wheel_radius: float = 0.027
    wheel_thickness: float = 0.005
    wheel1_angle: float = 60.0    # degrees — front-right
    wheel2_angle: float = 135.0   # degrees — back-right
    wheel3_angle: float = 225.0   # degrees — back-left
    wheel4_angle: float = 300.0   # degrees — front-left
    # Physics
    body_mass: float = 2.0        # kg
    wheel_mass: float = 0.2       # kg per wheel
    kicker_mass: float = 0.02     # kg
    kicker_damp_factor: float = 0.2
    roller_torque_factor: float = 0.06
    roller_perpendicular_torque_factor: float = 0.005
    kicker_friction: float = 0.8
    wheel_tangent_friction: float = 0.8
    wheel_perpendicular_friction: float = 0.05
    wheel_motor_max_torque: float = 0.2   # Nm
    max_linear_kick_speed: float = 10.0   # m/s
    max_chip_kick_speed: float = 10.0     # m/s
    # Velocity / acceleration limits
    acc_speedup_abs_max: float = 4.0      # m/s²
    acc_speedup_ang_max: float = 50.0     # rad/s²
    acc_brake_abs_max: float = 4.0        # m/s²
    acc_brake_ang_max: float = 50.0       # rad/s²
    vel_abs_max: float = 5.0              # m/s
    vel_ang_max: float = 20.0             # rad/s


PARSIAN_ROBOT = RobotConfig()

PARSIAN_NEW_ROBOT = RobotConfig(
    center_from_kicker=0.068,
    radius=0.0793,
    height=0.138,
)

# ---------------------------------------------------------------------------
# Ball physics
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class BallConfig:
    """Ball physics parameters."""
    radius: float = 0.0215        # m
    mass: float = 0.043           # kg
    friction: float = 0.05        # ground friction coefficient
    slip: float = 1.0
    bounce: float = 0.5           # coefficient of restitution
    bounce_vel: float = 0.1       # m/s, minimum velocity for bounce
    linear_damp: float = 0.004
    angular_damp: float = 0.004
    # Two-phase ball model
    acc_slide: float = -14.0      # m/s², sliding deceleration
    acc_roll: float = -0.7        # m/s², rolling deceleration
    k_switch: float = 0.7         # switch factor
    # Chip ball model
    chip_damp_xy_first: float = 0.6    # XY damping, first hop
    chip_damp_xy_other: float = 0.96   # XY damping, subsequent hops
    chip_damp_z: float = 0.42         # Z damping


# ---------------------------------------------------------------------------
# Simulation / world
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class SimConfig:
    """Simulation stepping parameters."""
    fps: float = 60.0
    dt: float = 1.0 / 60.0       # seconds per step
    sub_steps: int = 5            # physics sub-steps per frame
    gravity: float = 9.81         # m/s²
    auto_reset_turnover: bool = True


# ---------------------------------------------------------------------------
# Noise / realism
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class NoiseConfig:
    """Vision noise and vanishing for sim-to-real."""
    enabled: bool = False
    deviation_x: float = 0.003    # m (3 mm)
    deviation_y: float = 0.003    # m (3 mm)
    deviation_angle: float = 0.0349  # rad (~2 degrees)
    vanishing_enabled: bool = False
    blue_vanishing: float = 0.0
    yellow_vanishing: float = 0.0
    ball_vanishing: float = 0.0


# ---------------------------------------------------------------------------
# Domain randomization (for sim-to-real)
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class DomainRandomizationConfig:
    """Optional domain randomization ranges for sim-to-real transfer."""
    enabled: bool = False
    # Multiplicative noise range (1.0 = no change): [1 - range, 1 + range]
    ball_mass_range: float = 0.0       # ±fraction of nominal
    ball_friction_range: float = 0.0
    ball_bounce_range: float = 0.0
    robot_mass_range: float = 0.0
    wheel_friction_range: float = 0.0
    motor_torque_range: float = 0.0
    kick_speed_range: float = 0.0
    # Additive noise
    latency_range: float = 0.0        # seconds of command latency
    actuator_noise: float = 0.0       # std of gaussian noise on actuator commands


# ---------------------------------------------------------------------------
# Communication (for real-time mode)
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class CommConfig:
    """Network ports for real-time mode (grsim-compatible)."""
    vision_multicast_addr: str = "224.5.23.2"
    vision_multicast_port: int = 10020
    command_listen_port: int = 20011
    blue_status_port: int = 30011
    yellow_status_port: int = 30012
    sim_control_port: int = 10300
    blue_control_port: int = 10301
    yellow_control_port: int = 10302
    send_delay_ms: int = 0
    send_geometry_every: int = 120


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class CameraConfig:
    """Virtual camera parameters."""
    height: float = 4.0           # meters above field
    focal_length: float = 390.0   # pixels
    scaling_limit: float = 0.9
    num_cameras: int = 4


# ---------------------------------------------------------------------------
# Game configuration
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class GameConfig:
    """Match-level settings."""
    division: str = "A"           # "A" or "B"
    robots_per_team: int = 11     # robots per team (max 16)
    half_duration: float = 300.0  # seconds (5 min)
    halftime_duration: float = 300.0
    overtime_half: float = 150.0  # 2:30
    num_timeouts: int = 4
    timeout_duration: float = 300.0
    yellow_card_duration: float = 120.0  # 2 min
    free_kick_timeout: float = 5.0       # seconds (Div A)
    no_progress_timeout: float = 5.0
    keeper_held_ball_timeout: float = 5.0
    ball_placement_timeout: float = 30.0
    stop_distance: float = 0.5          # m from ball during STOP
    max_ball_speed: float = 6.5         # m/s
    max_dribble_dist: float = 1.0       # m


# ---------------------------------------------------------------------------
# Top-level config aggregating everything
# ---------------------------------------------------------------------------

@chex.dataclass(frozen=True)
class GrsaxConfig:
    """Top-level configuration bundling all sub-configs."""
    field: FieldConfig = FieldConfig()
    blue_robot: RobotConfig = RobotConfig()
    yellow_robot: RobotConfig = RobotConfig()
    ball: BallConfig = BallConfig()
    sim: SimConfig = SimConfig()
    noise: NoiseConfig = NoiseConfig()
    domain_rand: DomainRandomizationConfig = DomainRandomizationConfig()
    comm: CommConfig = CommConfig()
    camera: CameraConfig = CameraConfig()
    game: GameConfig = GameConfig()


def make_config(
    division: str = "A",
    robots_per_team: int = 11,
    **overrides,
) -> GrsaxConfig:
    """Create a GrsaxConfig with sensible defaults for the given division."""
    if division == "B":
        field = DIV_B_FIELD
        game = GameConfig(
            division="B",
            robots_per_team=min(robots_per_team, 6),
            free_kick_timeout=10.0,
            no_progress_timeout=10.0,
            keeper_held_ball_timeout=10.0,
        )
    else:
        field = DIV_A_FIELD
        game = GameConfig(
            division="A",
            robots_per_team=robots_per_team,
        )

    cfg = GrsaxConfig(field=field, game=game)

    # Apply any explicit overrides (e.g., make_config(division="A", sim=SimConfig(dt=0.01)))
    for key, value in overrides.items():
        cfg = cfg.replace(**{key: value})

    return cfg


# ---------------------------------------------------------------------------
# Precomputed derived quantities (as pure functions, not stored on config)
# ---------------------------------------------------------------------------

def wheel_angles_rad(cfg: RobotConfig) -> jnp.ndarray:
    """Return wheel angles as a (4,) jnp array in radians."""
    deg = jnp.array([
        cfg.wheel1_angle, cfg.wheel2_angle,
        cfg.wheel3_angle, cfg.wheel4_angle,
    ])
    return jnp.deg2rad(deg)


def robot_start_z(cfg: RobotConfig) -> float:
    """Z position of robot center at rest on the ground."""
    return cfg.height * 0.5 + cfg.wheel_radius * 1.1 + cfg.bottom_height


def field_half_length(cfg: FieldConfig) -> float:
    return cfg.length / 2.0


def field_half_width(cfg: FieldConfig) -> float:
    return cfg.width / 2.0


def field_total_length(cfg: FieldConfig) -> float:
    """Total length including margins."""
    return cfg.length + 2.0 * cfg.margin + 2.0 * cfg.referee_margin


def field_total_width(cfg: FieldConfig) -> float:
    """Total width including margins."""
    return cfg.width + 2.0 * cfg.margin + 2.0 * cfg.referee_margin
