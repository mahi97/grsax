"""Auto-referee — automated game rule enforcement in pure JAX.

Implements SSL game rules:
- Goal detection
- Ball out of bounds / out of field
- Double touch detection
- Speed limit violations
- Penalty area violations (multiple defenders)
- Pushing / crashing fouls (simplified)
- Game state machine (halt → stop → running → goal → kickoff)

All functions are pure JAX for use in training environments.
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import jax
import jax.numpy as jnp
import chex

from grsax.physics.state import SimState
from grsax.utils.geom import point_in_penalty_area, point_in_field, ball_in_goal


# ======================================================================
# Game state constants
# ======================================================================

STATE_HALT = 0
STATE_STOP = 1
STATE_RUNNING = 2
STATE_PREPARE_KICKOFF_BLUE = 3
STATE_PREPARE_KICKOFF_YELLOW = 4
STATE_PREPARE_PENALTY_BLUE = 5
STATE_PREPARE_PENALTY_YELLOW = 6
STATE_BALL_PLACEMENT_BLUE = 7
STATE_BALL_PLACEMENT_YELLOW = 8
STATE_GOAL_BLUE = 9
STATE_GOAL_YELLOW = 10
STATE_FREE_KICK_BLUE = 11
STATE_FREE_KICK_YELLOW = 12

# Foul types
FOUL_NONE = 0
FOUL_BALL_OUT = 1
FOUL_GOAL_BLUE = 2
FOUL_GOAL_YELLOW = 3
FOUL_DOUBLE_TOUCH = 4
FOUL_SPEED_VIOLATION = 5
FOUL_PENALTY_AREA = 6
FOUL_PUSHING = 7
FOUL_AIMLESS_KICK = 8
FOUL_BALL_SPEED = 9


# ======================================================================
# Referee state
# ======================================================================

@chex.dataclass(frozen=True)
class RefereeState:
    """Auto-referee tracking state."""
    game_state: jnp.ndarray         # () int32
    last_touch_team: jnp.ndarray    # () int32 — 0=blue, 1=yellow, -1=none
    last_touch_robot: jnp.ndarray   # () int32
    kickoff_team: jnp.ndarray       # () int32 — team that does next kickoff
    foul_code: jnp.ndarray          # () int32
    foul_team: jnp.ndarray          # () int32 — which team committed foul
    foul_pos: jnp.ndarray           # (2,) where foul occurred
    ball_last_in_field_pos: jnp.ndarray  # (2,) last ball pos inside field
    state_timer: jnp.ndarray        # () int32 — steps in current state
    goals_blue: jnp.ndarray         # () int32
    goals_yellow: jnp.ndarray       # () int32
    # Double touch tracking
    restart_touch_team: jnp.ndarray   # () int32 — who touched ball at restart
    restart_touch_robot: jnp.ndarray  # () int32
    restart_touched: jnp.ndarray      # () bool — has ball been touched since restart


def make_referee_state() -> RefereeState:
    return RefereeState(
        game_state=jnp.int32(STATE_PREPARE_KICKOFF_BLUE),
        last_touch_team=jnp.int32(-1),
        last_touch_robot=jnp.int32(-1),
        kickoff_team=jnp.int32(0),
        foul_code=jnp.int32(FOUL_NONE),
        foul_team=jnp.int32(-1),
        foul_pos=jnp.zeros(2),
        ball_last_in_field_pos=jnp.zeros(2),
        state_timer=jnp.int32(0),
        goals_blue=jnp.int32(0),
        goals_yellow=jnp.int32(0),
        restart_touch_team=jnp.int32(-1),
        restart_touch_robot=jnp.int32(-1),
        restart_touched=jnp.bool_(False),
    )


# ======================================================================
# Rule checks
# ======================================================================

@jax.jit
def check_goal(
    ball_pos: jnp.ndarray, # (3,)
    field_half_len: float,
    goal_width: float,
    goal_depth: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Check if ball is in either goal.

    Returns (goal_blue, goal_yellow) — True if team scored.
    """
    x = ball_pos[0]
    y = ball_pos[1]
    in_y = jnp.abs(y) < goal_width / 2.0

    # Ball past goal line into goal box
    goal_blue = in_y & (x > field_half_len)   # blue scores on positive-X side
    goal_yellow = in_y & (x < -field_half_len)  # yellow scores on negative-X side

    return goal_blue, goal_yellow


@jax.jit
def check_ball_out(
    ball_pos: jnp.ndarray,
    field_half_len: float,
    field_half_wid: float,
    goal_width: float,
) -> jnp.ndarray:
    """Check if ball is out of play (crossed boundary, not in goal)."""
    x = jnp.abs(ball_pos[0])
    y = jnp.abs(ball_pos[1])
    in_goal_y = jnp.abs(ball_pos[1]) < goal_width / 2.0

    out_x = (x > field_half_len) & ~in_goal_y  # past goal line but not in goal
    out_y = y > field_half_wid

    return out_x | out_y


@jax.jit
def check_speed_violation(
    ball_vel: jnp.ndarray,
    max_ball_speed: float,
) -> jnp.ndarray:
    """Check if ball exceeds maximum allowed speed (6.5 m/s in SSL rules)."""
    speed = jnp.sqrt(jnp.sum(ball_vel[:2] ** 2))
    return speed > max_ball_speed


@jax.jit
def check_penalty_area_violation(
    robot_pos: jnp.ndarray,    # (N, 2) robot positions
    robot_active: jnp.ndarray, # (N,) bool
    is_own_team: bool,         # True if checking own penalty area
    field_half_len: float,
    penalty_depth: float,
    goal_width: float,
    side: float,               # -1.0 for left side, +1.0 for right side
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Check how many robots are in the penalty area.

    SSL rules: only 1 defender (goalkeeper) allowed in own penalty area.

    Returns:
        (count_in_area, mask_in_area)
    """
    in_area = jax.vmap(lambda p: point_in_penalty_area(
        p, field_half_len, penalty_depth, goal_width, side,
    ))(robot_pos)
    in_area = in_area & robot_active
    count = jnp.sum(in_area.astype(jnp.int32))
    return count, in_area


@jax.jit
def check_robot_collision_foul(
    blue_pos: jnp.ndarray,     # (N, 2)
    blue_vel: jnp.ndarray,     # (N, 2)
    yellow_pos: jnp.ndarray,   # (N, 2)
    yellow_vel: jnp.ndarray,   # (N, 2)
    blue_active: jnp.ndarray,
    yellow_active: jnp.ndarray,
    robot_radius: float,
    crash_speed_threshold: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Detect if robots from different teams crash at high speed.

    Returns:
        (foul_occurred, offending_team)
    """
    # Pairwise distances between teams
    diff = blue_pos[:, None, :] - yellow_pos[None, :, :]  # (Nb, Ny, 2)
    dist_sq = jnp.sum(diff ** 2, axis=-1)  # (Nb, Ny)
    dist_val = jnp.sqrt(dist_sq + 1e-10)
    overlap = dist_val < (2.0 * robot_radius + 0.02)

    # Relative speed at collision
    rel_vel = blue_vel[:, None, :] - yellow_vel[None, :, :]  # (Nb, Ny, 2)
    rel_speed = jnp.sqrt(jnp.sum(rel_vel ** 2, axis=-1))

    # Active mask
    active_mask = blue_active[:, None] & yellow_active[None, :]

    # High-speed collision
    crash = overlap & (rel_speed > crash_speed_threshold) & active_mask
    any_crash = jnp.any(crash)

    # Determine offending team: faster robot is at fault
    blue_speeds = jnp.sqrt(jnp.sum(blue_vel ** 2, axis=-1))  # (Nb,)
    yellow_speeds = jnp.sqrt(jnp.sum(yellow_vel ** 2, axis=-1))  # (Ny,)

    # Find crash pair with highest relative speed
    crash_rel_speed = jnp.where(crash, rel_speed, 0.0)
    max_idx = jnp.argmax(crash_rel_speed.ravel())
    bi = max_idx // yellow_pos.shape[0]
    yi = max_idx % yellow_pos.shape[0]

    offending = jnp.where(blue_speeds[bi] > yellow_speeds[yi], jnp.int32(0), jnp.int32(1))

    return any_crash, offending


# ======================================================================
# Referee step
# ======================================================================

@jax.jit
def referee_step(
    sim: SimState,
    ref_state: RefereeState,
    field_half_len: float,
    field_half_wid: float,
    goal_width: float,
    goal_depth: float,
    penalty_depth: float,
    robot_radius: float,
    max_ball_speed: float,
    crash_speed: float,
) -> RefereeState:
    """Run one referee check step.

    Updates game state based on rule violations detected this frame.
    """
    ball_pos = sim.ball.pos
    ball_vel = sim.ball.vel

    # ── Goal check ──
    goal_blue, goal_yellow = check_goal(ball_pos, field_half_len, goal_width, goal_depth)

    # ── Ball out of bounds ──
    ball_out = check_ball_out(ball_pos, field_half_len, field_half_wid, goal_width)

    # ── Ball speed ──
    speed_violation = check_speed_violation(ball_vel, max_ball_speed)

    # ── Track last in-field position ──
    in_field = ~ball_out & ~goal_blue & ~goal_yellow
    new_last_pos = jnp.where(in_field, ball_pos[:2], ref_state.ball_last_in_field_pos)

    # ── Determine foul ──
    foul = jnp.int32(FOUL_NONE)
    foul_team = jnp.int32(-1)
    foul_pos = ref_state.foul_pos

    # Goal
    foul = jnp.where(goal_blue, jnp.int32(FOUL_GOAL_BLUE), foul)
    foul = jnp.where(goal_yellow, jnp.int32(FOUL_GOAL_YELLOW), foul)

    # Ball out
    foul = jnp.where(
        ball_out & (foul == FOUL_NONE),
        jnp.int32(FOUL_BALL_OUT), foul,
    )
    foul_team = jnp.asarray(jnp.where(
        ball_out & (foul == FOUL_BALL_OUT),
        sim.ball.last_touch_team,  # team that last touched gets foul against
        foul_team,
    ))
    foul_pos = jnp.where(
        ball_out & (foul == FOUL_BALL_OUT),
        ref_state.ball_last_in_field_pos,
        foul_pos,
    )

    # Ball speed violation
    foul = jnp.where(
        speed_violation & (foul == FOUL_NONE),
        jnp.int32(FOUL_BALL_SPEED), foul,
    )
    foul_team = jnp.where(
        speed_violation & (foul == FOUL_NONE),
        sim.ball.last_touch_team,
        foul_team,
    )

    # ── Game state transitions ──
    is_running = ref_state.game_state == STATE_RUNNING
    timer = ref_state.state_timer + 1

    # Goal → update score, transition to kickoff
    new_goals_blue = ref_state.goals_blue + jnp.where(goal_blue & is_running, 1, 0)
    new_goals_yellow = ref_state.goals_yellow + jnp.where(goal_yellow & is_running, 1, 0)

    new_game_state = ref_state.game_state

    # If goal scored during running → goal state → will transition to kickoff
    new_game_state = jnp.asarray(jnp.where(
        goal_blue & is_running, jnp.int32(STATE_GOAL_BLUE), new_game_state,
    ))
    new_game_state = jnp.asarray(jnp.where(
        goal_yellow & is_running, jnp.int32(STATE_GOAL_YELLOW), new_game_state,
    ))

    # If ball out during running → stop → free kick
    new_game_state = jnp.asarray(jnp.where(
        ball_out & is_running & ~goal_blue & ~goal_yellow,
        jnp.int32(STATE_STOP), new_game_state,
    ))

    # Goal state → prepare kickoff after timer
    is_goal_state = (new_game_state == STATE_GOAL_BLUE) | (new_game_state == STATE_GOAL_YELLOW)
    new_game_state = jnp.asarray(jnp.where(
        is_goal_state & (timer > 60),  # ~1s at 60fps
        jnp.asarray(jnp.where(
            new_game_state == STATE_GOAL_BLUE,
            jnp.int32(STATE_PREPARE_KICKOFF_YELLOW),  # scored by blue → yellow kicks off
            jnp.int32(STATE_PREPARE_KICKOFF_BLUE),
        )),
        new_game_state,
    ))

    # Prepare states → running after timer
    is_prepare = (
        (new_game_state == STATE_PREPARE_KICKOFF_BLUE) |
        (new_game_state == STATE_PREPARE_KICKOFF_YELLOW) |
        (new_game_state == STATE_PREPARE_PENALTY_BLUE) |
        (new_game_state == STATE_PREPARE_PENALTY_YELLOW)
    )
    new_game_state = jnp.asarray(jnp.where(
        is_prepare & (timer > 120),  # ~2s
        jnp.int32(STATE_RUNNING),
        new_game_state,
    ))

    # Stop → free kick after timer
    is_stop = new_game_state == STATE_STOP
    new_game_state = jnp.asarray(jnp.where(
        is_stop & (timer > 60),
        jnp.asarray(jnp.where(
            foul_team == 0,
            jnp.int32(STATE_FREE_KICK_YELLOW),  # foul by blue → yellow gets free kick
            jnp.int32(STATE_FREE_KICK_BLUE),
        )),
        new_game_state,
    ))

    # Free kick → running after timer
    is_free = (new_game_state == STATE_FREE_KICK_BLUE) | (new_game_state == STATE_FREE_KICK_YELLOW)
    new_game_state = jnp.asarray(jnp.where(
        is_free & (timer > 60),
        jnp.int32(STATE_RUNNING),
        new_game_state,
    ))

    # Reset timer on state change
    new_timer = jnp.where(
        new_game_state != ref_state.game_state,
        jnp.int32(0), timer,
    )

    # Track touch on restart
    ball_touched = jnp.any(sim.blue.has_ball_contact) | jnp.any(sim.yellow.has_ball_contact)
    new_restart_touched = ref_state.restart_touched | ball_touched

    return ref_state.replace(
        game_state=new_game_state,
        last_touch_team=sim.ball.last_touch_team,
        last_touch_robot=sim.ball.last_touch_robot,
        foul_code=foul,
        foul_team=foul_team,
        foul_pos=foul_pos,
        ball_last_in_field_pos=new_last_pos,
        state_timer=new_timer,
        goals_blue=new_goals_blue,
        goals_yellow=new_goals_yellow,
        restart_touched=new_restart_touched,
    )
