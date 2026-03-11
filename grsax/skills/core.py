"""Core skills — pure JAX implementations of SSL robot skills.

Each skill is a pure function: (state, params) → (velocity_command, new_skill_state)

Skills:
- goto_point: Navigate to a position with target orientation
- kick_to_point: Approach ball and kick toward target
- chip_to_point: Approach ball and chip toward target
- receive_ball: Position to receive incoming ball
- one_touch_kick: Redirect ball without stopping it
- dribble_to_point: Dribble ball to position
- mark_opponent: Shadow an opponent
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import jax
import jax.numpy as jnp
import chex

from grsax.utils.geom import (
    vec2, norm, normalize, dist, angle_of, angle_diff, angle_normalize, rotate,
)
from grsax.skills.navigation import navigate_to_point, navigate_to_point_with_approach


# ======================================================================
# Skill state (carried between steps)
# ======================================================================

@chex.dataclass(frozen=True)
class SkillState:
    """Generic skill state — integer state var + timer + aux."""
    phase: jnp.ndarray         # () int32 — state machine phase
    timer: jnp.ndarray         # () int32 — steps in current phase
    target_pos: jnp.ndarray    # (2,) current skill target
    target_orient: jnp.ndarray # () float32 — target orientation
    aux: jnp.ndarray           # (4,) auxiliary data


def make_skill_state(
    target_pos: jnp.ndarray | None = None,
    target_orient: float = 0.0,
) -> SkillState:
    if target_pos is None:
        target_pos = jnp.zeros(2)
    return SkillState(
        phase=jnp.int32(0),
        timer=jnp.int32(0),
        target_pos=jnp.array(target_pos, dtype=jnp.float32),
        target_orient=jnp.float32(target_orient),
        aux=jnp.zeros(4, dtype=jnp.float32),
    )


# ======================================================================
# Skill output
# ======================================================================

@chex.dataclass(frozen=True)
class SkillOutput:
    """Output from a skill function."""
    vx: jnp.ndarray            # () float32 — robot-local forward velocity
    vy: jnp.ndarray            # () float32 — robot-local lateral velocity
    vw: jnp.ndarray            # () float32 — angular velocity
    kick_speed: jnp.ndarray    # () float32 — flat kick speed (0 = no kick)
    chip_speed: jnp.ndarray    # () float32 — chip kick speed (0 = no chip)
    dribbler_on: jnp.ndarray   # () bool — dribbler active


def make_skill_output(
    vx=0.0, vy=0.0, vw=0.0,
    kick_speed=0.0, chip_speed=0.0,
    dribbler_on=False,
) -> SkillOutput:
    return SkillOutput(
        vx=jnp.float32(vx),
        vy=jnp.float32(vy),
        vw=jnp.float32(vw),
        kick_speed=jnp.float32(kick_speed),
        chip_speed=jnp.float32(chip_speed),
        dribbler_on=jnp.bool_(dribbler_on),
    )


# ======================================================================
# Goto Point
# ======================================================================

@jax.jit
def goto_point(
    robot_pos: jnp.ndarray,    # (2,)
    robot_vel: jnp.ndarray,    # (2,)
    robot_orient: float,
    target_pos: jnp.ndarray,   # (2,)
    target_orient: float,
    max_vel: float,
    max_accel: float,
) -> SkillOutput:
    """Navigate to target position and orientation."""
    vel_cmd, ang_vel = navigate_to_point(
        robot_pos, robot_vel, robot_orient,
        target_pos, target_orient, max_vel, max_accel,
    )

    # Convert world velocity to robot-local frame
    cos_o = jnp.cos(robot_orient)
    sin_o = jnp.sin(robot_orient)
    local_vx = vel_cmd[0] * cos_o + vel_cmd[1] * sin_o
    local_vy = -vel_cmd[0] * sin_o + vel_cmd[1] * cos_o

    return make_skill_output(vx=local_vx, vy=local_vy, vw=ang_vel)


# ======================================================================
# Kick to Point
# ======================================================================

@jax.jit
def kick_to_point(
    robot_pos: jnp.ndarray,    # (2,)
    robot_vel: jnp.ndarray,    # (2,)
    robot_orient: float,
    ball_pos: jnp.ndarray,     # (2,)
    ball_vel: jnp.ndarray,     # (2,)
    kick_target: jnp.ndarray,  # (2,) where to kick toward
    max_vel: float,
    max_accel: float,
    max_kick_speed: float,
    has_contact: bool,
    skill_state: SkillState,
) -> tuple[SkillOutput, SkillState]:
    """Approach ball and kick toward target.

    State machine:
        0: Approach — get behind ball relative to kick direction
        1: Align — face the ball, fine-tune position
        2: Kick — activate kicker when ball is in contact
    """
    # Kick direction
    kick_dir = angle_of(kick_target - ball_pos)

    # Approach point: behind ball, offset by robot radius + ball radius
    approach_dist = 0.15
    approach_pos = ball_pos - jnp.array([jnp.cos(kick_dir), jnp.sin(kick_dir)]) * approach_dist

    # Distance to ball and approach point
    d_ball = dist(robot_pos, ball_pos)
    d_approach = dist(robot_pos, approach_pos)

    # Phase 0: Approach behind ball
    phase_0_output = goto_point(
        robot_pos, robot_vel, robot_orient,
        approach_pos, kick_dir, max_vel, max_accel,
    )

    # Phase 1: Align and approach ball
    align_vel = jnp.minimum(d_ball * 3.0, max_vel * 0.5)
    ball_dir = angle_of(ball_pos - robot_pos)
    align_vx = align_vel * jnp.cos(ball_dir - robot_orient)
    align_vy = align_vel * jnp.sin(ball_dir - robot_orient)
    angle_err = angle_diff(robot_orient, kick_dir)
    phase_1_output = make_skill_output(
        vx=align_vx, vy=align_vy,
        vw=4.0 * angle_err,
        dribbler_on=True,
    )

    # Phase 2: Kick
    phase_2_output = make_skill_output(
        vx=0.5, vy=0.0, vw=2.0 * angle_err,
        kick_speed=max_kick_speed,
        dribbler_on=False,
    )

    # Phase transitions
    new_phase = jnp.where(
        skill_state.phase == 0,
        jnp.where(d_approach < 0.1, jnp.int32(1), jnp.int32(0)),
        jnp.where(
            skill_state.phase == 1,
            jnp.where(
                has_contact & (jnp.abs(angle_err) < 0.15),
                jnp.int32(2),
                jnp.int32(1),
            ),
            jnp.int32(2),
        ),
    )

    # Re-enter approach if ball moved
    ball_moved = dist(ball_pos, skill_state.target_pos) > 0.3
    new_phase = jnp.where(ball_moved & (new_phase > 0), jnp.int32(0), new_phase)

    # Select output based on phase
    output = jax.tree.map(
        lambda a, b, c: jnp.where(new_phase == 0, a, jnp.where(new_phase == 1, b, c)),
        phase_0_output, phase_1_output, phase_2_output,
    )

    new_state = skill_state.replace(
        phase=new_phase,
        timer=jnp.where(new_phase != skill_state.phase, jnp.int32(0), skill_state.timer + 1),
        target_pos=ball_pos,
    )

    return output, new_state


# ======================================================================
# Chip to Point
# ======================================================================

@jax.jit
def chip_to_point(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    chip_target: jnp.ndarray,
    max_vel: float,
    max_accel: float,
    max_chip_speed: float,
    chip_angle: float,
    has_contact: bool,
    skill_state: SkillState,
) -> tuple[SkillOutput, SkillState]:
    """Approach ball and chip toward target. Same as kick_to_point but chips."""
    output, new_state = kick_to_point(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, chip_target,
        max_vel, max_accel, max_chip_speed,
        has_contact, skill_state,
    )
    # Convert flat kick to chip
    output = output.replace(
        kick_speed=jnp.float32(0.0),
        chip_speed=jnp.where(output.kick_speed > 0, max_chip_speed, 0.0),
    )
    return output, new_state


# ======================================================================
# Receive Ball
# ======================================================================

@jax.jit
def receive_ball(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    max_vel: float,
    max_accel: float,
) -> SkillOutput:
    """Position to receive incoming ball.

    Predicts ball trajectory and moves to intercept point.
    """
    ball_speed = norm(ball_vel)

    # Predict where ball will be when it reaches robot's Y-line
    # Simple linear prediction
    t_intercept = jnp.where(
        ball_speed > 0.1,
        dist(robot_pos, ball_pos) / (ball_speed + 1e-10),
        0.0,
    )
    t_intercept = jnp.clip(t_intercept, 0.0, 3.0)  # max 3s lookahead

    predicted_ball = ball_pos + ball_vel * t_intercept

    # Face the ball
    target_orient = angle_of(ball_pos - robot_pos)

    output = goto_point(
        robot_pos, robot_vel, robot_orient,
        predicted_ball, target_orient, max_vel, max_accel,
    )
    return output.replace(dribbler_on=jnp.bool_(True))


# ======================================================================
# One-Touch Kick (redirect without stopping)
# ======================================================================

@jax.jit
def one_touch_kick(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    kick_target: jnp.ndarray,
    max_vel: float,
    max_accel: float,
    max_kick_speed: float,
    has_contact: bool,
) -> SkillOutput:
    """One-touch redirect: position to deflect ball toward target.

    Computes the bisector angle between incoming ball direction and
    desired kick direction, then positions robot to redirect.
    """
    ball_speed = norm(ball_vel)

    # Ball incoming direction (reversed)
    incoming_dir = angle_of(-ball_vel)

    # Desired outgoing direction
    outgoing_dir = angle_of(kick_target - ball_pos)

    # Bisector angle (where robot should face)
    bisector = angle_normalize(
        (incoming_dir + outgoing_dir) / 2.0
    )

    # Intercept point: predict ball position
    t_intercept = dist(robot_pos, ball_pos) / (ball_speed + max_vel + 1e-10)
    t_intercept = jnp.clip(t_intercept, 0.0, 2.0)
    intercept_pos = ball_pos + ball_vel * t_intercept

    output = goto_point(
        robot_pos, robot_vel, robot_orient,
        intercept_pos, bisector, max_vel * 1.2, max_accel,
    )

    # Kick when in contact
    return output.replace(
        kick_speed=jnp.where(has_contact, max_kick_speed, 0.0),
        dribbler_on=jnp.bool_(False),
    )


# ======================================================================
# Dribble to Point
# ======================================================================

@jax.jit
def dribble_to_point(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    dribble_target: jnp.ndarray,
    max_vel: float,
    max_accel: float,
    has_contact: bool,
    skill_state: SkillState,
) -> tuple[SkillOutput, SkillState]:
    """Dribble ball to target position.

    State machine:
        0: Get behind ball
        1: Approach and engage dribbler
        2: Dribble toward target
    """
    d_ball = dist(robot_pos, ball_pos)
    target_dir = angle_of(dribble_target - ball_pos)

    # Phase 0: Get behind ball
    behind_pos = ball_pos - jnp.array([jnp.cos(target_dir), jnp.sin(target_dir)]) * 0.15
    phase_0 = goto_point(
        robot_pos, robot_vel, robot_orient,
        behind_pos, target_dir, max_vel, max_accel,
    )

    # Phase 1: Approach ball with dribbler on
    approach_speed = jnp.minimum(d_ball * 2.0, 1.0)
    ball_dir = angle_of(ball_pos - robot_pos)
    phase_1 = make_skill_output(
        vx=approach_speed * jnp.cos(ball_dir - robot_orient),
        vy=approach_speed * jnp.sin(ball_dir - robot_orient),
        vw=4.0 * angle_diff(robot_orient, target_dir),
        dribbler_on=True,
    )

    # Phase 2: Dribble toward target
    dribble_speed = jnp.minimum(dist(robot_pos, dribble_target) * 2.0, max_vel * 0.6)
    dribble_dir = angle_of(dribble_target - robot_pos)
    phase_2 = make_skill_output(
        vx=dribble_speed * jnp.cos(dribble_dir - robot_orient),
        vy=dribble_speed * jnp.sin(dribble_dir - robot_orient),
        vw=3.0 * angle_diff(robot_orient, dribble_dir),
        dribbler_on=True,
    )

    # Transitions
    d_behind = dist(robot_pos, behind_pos)
    angle_err = jnp.abs(angle_diff(robot_orient, target_dir))

    new_phase = jnp.where(
        skill_state.phase == 0,
        jnp.where((d_behind < 0.1) & (angle_err < 0.2), jnp.int32(1), jnp.int32(0)),
        jnp.where(
            skill_state.phase == 1,
            jnp.where(has_contact, jnp.int32(2), jnp.int32(1)),
            jnp.where(~has_contact, jnp.int32(0), jnp.int32(2)),
        ),
    )

    output = jax.tree.map(
        lambda a, b, c: jnp.where(new_phase == 0, a, jnp.where(new_phase == 1, b, c)),
        phase_0, phase_1, phase_2,
    )

    new_state = skill_state.replace(
        phase=new_phase,
        timer=jnp.where(new_phase != skill_state.phase, jnp.int32(0), skill_state.timer + 1),
        target_pos=ball_pos,
    )

    return output, new_state


# ======================================================================
# Mark Opponent
# ======================================================================

@jax.jit
def mark_opponent(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    opponent_pos: jnp.ndarray,
    own_goal_pos: jnp.ndarray,  # (2,) center of own goal
    ball_pos: jnp.ndarray,
    max_vel: float,
    max_accel: float,
    mark_dist: float,           # how far from opponent to stand
) -> SkillOutput:
    """Position between opponent and own goal to block passing lanes."""
    # Direction from opponent to own goal
    to_goal = own_goal_pos - opponent_pos
    to_goal_dir = angle_of(to_goal)
    to_goal_norm = normalize(to_goal)

    # Mark position: between opponent and goal
    mark_pos = opponent_pos + to_goal_norm * mark_dist

    # Face the ball
    face_dir = angle_of(ball_pos - mark_pos)

    return goto_point(
        robot_pos, robot_vel, robot_orient,
        mark_pos, face_dir, max_vel, max_accel,
    )
