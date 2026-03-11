"""Roles — high-level robot behaviors built from skills.

Each role orchestrates one or more skills to fulfill a tactical function.
Roles are pure JAX functions: (observations, role_state, params) → (skill_output, new_role_state)

Roles:
- Goalkeeper
- Attacker (with ball possession)
- Striker (without ball, offensive positioning)
- Defender
- Support (positioning for pass reception)
- Wall (penalty/free-kick wall)
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import jax
import jax.numpy as jnp
import chex

from grsax.utils.geom import (
    vec2, norm, normalize, dist, angle_of, angle_diff, angle_normalize,
    point_in_penalty_area,
)
from grsax.skills.core import (
    SkillOutput, SkillState, make_skill_output, make_skill_state,
    goto_point, kick_to_point, receive_ball, dribble_to_point, mark_opponent,
)


# ======================================================================
# Role state
# ======================================================================

@chex.dataclass(frozen=True)
class RoleState:
    """State for a role — wraps skill state + role-specific vars."""
    role_id: jnp.ndarray       # () int32 — which role is assigned
    skill_state: SkillState
    phase: jnp.ndarray         # () int32 — role-level state machine
    timer: jnp.ndarray         # () int32
    aux: jnp.ndarray           # (4,) role-specific auxiliary data


def make_role_state(role_id: int = 0) -> RoleState:
    return RoleState(
        role_id=jnp.int32(role_id),
        skill_state=make_skill_state(),
        phase=jnp.int32(0),
        timer=jnp.int32(0),
        aux=jnp.zeros(4, dtype=jnp.float32),
    )


# Role IDs
ROLE_GOALKEEPER = 0
ROLE_ATTACKER = 1
ROLE_STRIKER = 2
ROLE_DEFENDER = 3
ROLE_SUPPORT = 4
ROLE_WALL = 5


# ======================================================================
# Goalkeeper
# ======================================================================

@jax.jit
def goalkeeper(
    robot_pos: jnp.ndarray,   # (2,)
    robot_vel: jnp.ndarray,   # (2,)
    robot_orient: float,
    ball_pos: jnp.ndarray,    # (2,)
    ball_vel: jnp.ndarray,    # (2,)
    goal_pos: jnp.ndarray,    # (2,) center of own goal
    goal_width: float,
    penalty_depth: float,
    has_contact: bool,
    max_vel: float,
    max_accel: float,
    field_half_len: float,
    role_state: RoleState,
) -> tuple[SkillOutput, RoleState]:
    """Goalkeeper behavior.

    Phase 0: Track ball laterally on goal line
    Phase 1: Rush out to clear ball when it's close
    Phase 2: Kick ball away if in possession
    """
    # Goal line position: clamp Y to goal width
    goal_x = goal_pos[0]
    ideal_y = jnp.clip(ball_pos[1], -goal_width / 2.0 + 0.05, goal_width / 2.0 - 0.05)

    # Predict ball: if heading toward goal, move to predicted intercept
    ball_speed = norm(ball_vel)
    ball_heading_to_goal = (ball_vel[0] * jnp.sign(goal_x)) < 0  # heading toward our goal
    t_to_goal = jnp.abs(ball_pos[0] - goal_x) / (jnp.abs(ball_vel[0]) + 1e-10)
    t_to_goal = jnp.clip(t_to_goal, 0.0, 2.0)
    predicted_y = ball_pos[1] + ball_vel[1] * t_to_goal
    predicted_y = jnp.clip(predicted_y, -goal_width / 2.0 + 0.05, goal_width / 2.0 - 0.05)

    track_y = jnp.where(ball_heading_to_goal & (ball_speed > 0.3), predicted_y, ideal_y)
    track_pos = jnp.array([goal_x + jnp.sign(goal_x) * 0.1, track_y])

    # Distance to ball
    d_ball = dist(robot_pos, ball_pos)
    ball_in_penalty = point_in_penalty_area(
        ball_pos, field_half_len, penalty_depth, goal_width,
        side=jnp.where(goal_x < 0, -1.0, 1.0),
    )

    # Phase 0: Track on goal line
    phase_0_output = goto_point(
        robot_pos, robot_vel, robot_orient,
        track_pos, angle_of(ball_pos - track_pos),
        max_vel, max_accel,
    )

    # Phase 1: Rush out to clear
    rush_target = ball_pos
    phase_1_output = goto_point(
        robot_pos, robot_vel, robot_orient,
        rush_target, angle_of(ball_pos - robot_pos),
        max_vel * 1.2, max_accel,
    )
    phase_1_output = phase_1_output.replace(dribbler_on=jnp.bool_(True))

    # Phase 2: Kick away (toward opponent side)
    kick_dir = jnp.where(goal_x < 0, 0.0, jnp.pi)
    kick_target = robot_pos + jnp.array([jnp.cos(kick_dir), jnp.sin(kick_dir)]) * 5.0
    phase_2_output = make_skill_output(
        vx=0.3, vw=2.0 * angle_diff(robot_orient, kick_dir),
        kick_speed=8.0,
    )

    # Phase transitions
    new_phase = jnp.where(
        role_state.phase == 0,
        jnp.where(ball_in_penalty & (d_ball < 1.5), jnp.int32(1), jnp.int32(0)),
        jnp.where(
            role_state.phase == 1,
            jnp.where(has_contact, jnp.int32(2),
                      jnp.where(~ball_in_penalty, jnp.int32(0), jnp.int32(1))),
            jnp.where(~has_contact, jnp.int32(0), jnp.int32(2)),
        ),
    )

    output = jax.tree.map(
        lambda a, b, c: jnp.where(new_phase == 0, a, jnp.where(new_phase == 1, b, c)),
        phase_0_output, phase_1_output, phase_2_output,
    )

    new_state = role_state.replace(
        phase=new_phase,
        timer=jnp.where(new_phase != role_state.phase, jnp.int32(0), role_state.timer + 1),
    )

    return output, new_state


# ======================================================================
# Attacker (has ball or goes for ball)
# ======================================================================

@jax.jit
def attacker(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    opp_goal_pos: jnp.ndarray,  # (2,) center of opponent goal
    has_contact: bool,
    max_vel: float,
    max_accel: float,
    max_kick_speed: float,
    role_state: RoleState,
) -> tuple[SkillOutput, RoleState]:
    """Attacker behavior: get ball, dribble or shoot.

    Phase 0: Approach ball
    Phase 1: Dribble toward goal
    Phase 2: Shoot at goal
    """
    d_ball = dist(robot_pos, ball_pos)
    d_goal = dist(robot_pos, opp_goal_pos)

    # Phase 0: Approach ball
    output_0, ss_0 = kick_to_point(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, opp_goal_pos,
        max_vel, max_accel, max_kick_speed,
        has_contact, role_state.skill_state,
    )

    # Phase 1: Dribble toward goal
    output_1, ss_1 = dribble_to_point(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, opp_goal_pos,
        max_vel * 0.7, max_accel,
        has_contact, role_state.skill_state,
    )

    # Phase 2: Shoot
    output_2 = make_skill_output(
        vx=0.3,
        vw=2.0 * angle_diff(robot_orient, angle_of(opp_goal_pos - robot_pos)),
        kick_speed=max_kick_speed,
    )

    # Transitions
    new_phase = jnp.where(
        role_state.phase == 0,
        jnp.where(has_contact & (d_goal > 3.0), jnp.int32(1),
                  jnp.where(has_contact & (d_goal <= 3.0), jnp.int32(2), jnp.int32(0))),
        jnp.where(
            role_state.phase == 1,
            jnp.where(~has_contact, jnp.int32(0),
                      jnp.where(d_goal < 3.0, jnp.int32(2), jnp.int32(1))),
            jnp.where(~has_contact, jnp.int32(0), jnp.int32(2)),
        ),
    )

    output = jax.tree.map(
        lambda a, b, c: jnp.where(new_phase == 0, a, jnp.where(new_phase == 1, b, c)),
        output_0, output_1, output_2,
    )
    new_ss = jax.tree.map(
        lambda a, b: jnp.where(new_phase <= 1, a, b),
        ss_0, ss_1,
    )

    new_state = role_state.replace(
        phase=new_phase,
        skill_state=new_ss,
        timer=jnp.where(new_phase != role_state.phase, jnp.int32(0), role_state.timer + 1),
    )

    return output, new_state


# ======================================================================
# Defender
# ======================================================================

@jax.jit
def defender(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    own_goal_pos: jnp.ndarray,
    defense_pos: jnp.ndarray,  # (2,) assigned defense position
    has_contact: bool,
    max_vel: float,
    max_accel: float,
    role_state: RoleState,
) -> tuple[SkillOutput, RoleState]:
    """Defender behavior: hold position, intercept if ball is near.

    Phase 0: Hold defensive position
    Phase 1: Intercept ball when close
    Phase 2: Clear ball away
    """
    d_ball = dist(robot_pos, ball_pos)

    # Phase 0: Position at defense point facing ball
    output_0 = goto_point(
        robot_pos, robot_vel, robot_orient,
        defense_pos, angle_of(ball_pos - defense_pos),
        max_vel, max_accel,
    )

    # Phase 1: Intercept
    output_1 = receive_ball(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, max_vel, max_accel,
    )

    # Phase 2: Clear (kick toward opponent side)
    clear_dir = angle_of(-own_goal_pos)
    clear_target = robot_pos + jnp.array([jnp.cos(clear_dir), jnp.sin(clear_dir)]) * 10.0
    output_2 = make_skill_output(
        vx=0.3,
        vw=3.0 * angle_diff(robot_orient, clear_dir),
        kick_speed=8.0,
    )

    # Transitions
    approaching = (ball_vel[0] * jnp.sign(own_goal_pos[0])) < -0.5  # coming toward our goal
    new_phase = jnp.where(
        role_state.phase == 0,
        jnp.where((d_ball < 2.0) & approaching, jnp.int32(1), jnp.int32(0)),
        jnp.where(
            role_state.phase == 1,
            jnp.where(has_contact, jnp.int32(2),
                      jnp.where(d_ball > 3.0, jnp.int32(0), jnp.int32(1))),
            jnp.where(~has_contact, jnp.int32(0), jnp.int32(2)),
        ),
    )

    output = jax.tree.map(
        lambda a, b, c: jnp.where(new_phase == 0, a, jnp.where(new_phase == 1, b, c)),
        output_0, output_1, output_2,
    )

    new_state = role_state.replace(
        phase=new_phase,
        timer=jnp.where(new_phase != role_state.phase, jnp.int32(0), role_state.timer + 1),
    )

    return output, new_state


# ======================================================================
# Support (off-ball offensive positioning)
# ======================================================================

@jax.jit
def support(
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    support_pos: jnp.ndarray,  # (2,) assigned support position
    max_vel: float,
    max_accel: float,
) -> SkillOutput:
    """Support positioning: move to assigned position facing ball."""
    face_dir = angle_of(ball_pos - support_pos)
    return goto_point(
        robot_pos, robot_vel, robot_orient,
        support_pos, face_dir, max_vel, max_accel,
    )


# ======================================================================
# Role dispatcher
# ======================================================================

@jax.jit
def dispatch_role(
    role_id: int,
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_orient: float,
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    has_contact: bool,
    own_goal_pos: jnp.ndarray,
    opp_goal_pos: jnp.ndarray,
    assigned_pos: jnp.ndarray,  # (2,) role-specific position
    max_vel: float,
    max_accel: float,
    max_kick_speed: float,
    goal_width: float,
    penalty_depth: float,
    field_half_len: float,
    role_state: RoleState,
) -> tuple[SkillOutput, RoleState]:
    """Dispatch to appropriate role function based on role_id."""
    # Goalkeeper
    gk_out, gk_state = goalkeeper(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, own_goal_pos, goal_width, penalty_depth,
        has_contact, max_vel, max_accel, field_half_len, role_state,
    )

    # Attacker
    att_out, att_state = attacker(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, opp_goal_pos,
        has_contact, max_vel, max_accel, max_kick_speed, role_state,
    )

    # Defender
    def_out, def_state = defender(
        robot_pos, robot_vel, robot_orient,
        ball_pos, ball_vel, own_goal_pos, assigned_pos,
        has_contact, max_vel, max_accel, role_state,
    )

    # Support
    sup_out = support(
        robot_pos, robot_vel, robot_orient,
        ball_pos, assigned_pos, max_vel, max_accel,
    )
    sup_state = role_state

    # Select based on role_id
    def select_field(gk, att, _def, sup):
        return jnp.where(
            role_id == ROLE_GOALKEEPER, gk,
            jnp.where(
                (role_id == ROLE_ATTACKER) | (role_id == ROLE_STRIKER), att,
                jnp.where(role_id == ROLE_DEFENDER, _def, sup),
            ),
        )

    output = jax.tree.map(select_field, gk_out, att_out, def_out, sup_out)
    new_role_state = jax.tree.map(select_field, gk_state, att_state, def_state, sup_state)

    return output, new_role_state
