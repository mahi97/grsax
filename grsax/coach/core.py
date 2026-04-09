"""Coach — play selection and role assignment.

The coach observes the game state and:
1. Selects a play (offensive / defensive / special)
2. Assigns roles to each robot
3. Computes role-specific target positions

Ported from legacy-ssl play/coach system as pure JAX.
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import chex

from grsax.utils.geom import (
    norm, dist, angle_of, pairwise_dist,
)
from grsax.roles.core import (
    ROLE_GOALKEEPER, ROLE_ATTACKER, ROLE_DEFENDER, ROLE_SUPPORT,
    RoleState, make_role_state,
)


# ======================================================================
# Play IDs
# ======================================================================

PLAY_NORMAL_ATTACK = 0
PLAY_NORMAL_DEFENSE = 1
PLAY_KICKOFF_ATTACK = 2
PLAY_KICKOFF_DEFENSE = 3
PLAY_PENALTY_ATTACK = 4
PLAY_PENALTY_DEFENSE = 5
PLAY_FREE_KICK_ATTACK = 6
PLAY_FREE_KICK_DEFENSE = 7
PLAY_STOP = 8
PLAY_HALT = 9


# ======================================================================
# Coach state
# ======================================================================

@chex.dataclass(frozen=True)
class CoachState:
    """Coach decision state."""
    play_id: jnp.ndarray            # () int32
    role_assignments: jnp.ndarray  # (N,) int — role ID per robot
    role_positions: jnp.ndarray    # (N, 2) — assigned position per robot
    role_states: RoleState         # batched over N robots
    play_timer: jnp.ndarray        # () int32


def make_coach_state(n_robots: int) -> CoachState:
    return CoachState(
        play_id=jnp.int32(PLAY_NORMAL_DEFENSE),
        role_assignments=jnp.zeros(n_robots, dtype=jnp.int32),
        role_positions=jnp.zeros((n_robots, 2), dtype=jnp.float32),
        role_states=jax.tree.map(
            lambda x: jnp.stack([x] * n_robots),
            make_role_state(),
        ),
        play_timer=jnp.int32(0),
    )


# ======================================================================
# Play selection
# ======================================================================

@jax.jit
def select_play(
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    own_team_pos: jnp.ndarray,   # (N, 2)
    opp_team_pos: jnp.ndarray,   # (N, 2)
    own_goal_pos: jnp.ndarray,   # (2,)
    opp_goal_pos: jnp.ndarray,   # (2,)
    game_state: int,             # SSL-style referee state enum
    current_play: int,
) -> jnp.ndarray:
    """Select play based on game state and ball position.

    Simple heuristic-based play selection:
    - Ball in own half → defense
    - Ball in opp half → attack
    - HALT / STOP states override the tactical play
    """
    # SSL referee enums used by grsax.autoref:
    # 0 = HALT, 1 = STOP, 2 = RUNNING, higher values = special restart states.
    is_halt = game_state == 0
    is_stop = game_state == 1

    # Ball position heuristic
    ball_in_own_half = (ball_pos[0] * jnp.sign(own_goal_pos[0])) > 0

    # Distance from ball to own goal
    d_ball_own_goal = dist(ball_pos, own_goal_pos)
    d_ball_opp_goal = dist(ball_pos, opp_goal_pos)

    # Find closest robot to ball on each team
    own_d = jnp.sqrt(jnp.sum((own_team_pos - ball_pos[None, :2]) ** 2, axis=-1))
    opp_d = jnp.sqrt(jnp.sum((opp_team_pos - ball_pos[None, :2]) ** 2, axis=-1))
    own_closest = jnp.min(own_d)
    opp_closest = jnp.min(opp_d)

    # We have possession if our closest robot is closer
    we_have_ball = own_closest < opp_closest

    play = jnp.where(
        is_halt, jnp.int32(PLAY_HALT),
        jnp.where(
            is_stop, jnp.int32(PLAY_STOP),
            jnp.where(
                we_have_ball | ~ball_in_own_half,
                jnp.int32(PLAY_NORMAL_ATTACK),
                jnp.int32(PLAY_NORMAL_DEFENSE),
            ),
        ),
    )

    return play


# ======================================================================
# Role assignment
# ======================================================================

@functools.partial(jax.jit, static_argnums=(0,))
def assign_roles_attack(
    n_robots: int,
    own_pos: jnp.ndarray,       # (N, 2)
    ball_pos: jnp.ndarray,      # (2,)
    opp_goal_pos: jnp.ndarray,  # (2,)
    own_goal_pos: jnp.ndarray,  # (2,)
    field_half_len: float,
    field_half_wid: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Assign roles for attacking play.

    Returns:
        (role_ids (N,), role_positions (N, 2))
    """
    roles = jnp.zeros(n_robots, dtype=jnp.int32)
    positions = jnp.zeros((n_robots, 2), dtype=jnp.float32)

    # Robot 0: Goalkeeper
    roles = roles.at[0].set(ROLE_GOALKEEPER)
    positions = positions.at[0].set(own_goal_pos + jnp.array([jnp.sign(own_goal_pos[0]) * 0.1, 0.0]))

    # Find closest to ball (excluding GK) → Attacker
    d_to_ball = jnp.sqrt(jnp.sum((own_pos[1:] - ball_pos[None, :]) ** 2, axis=-1))
    attacker_idx = jnp.argmin(d_to_ball) + 1

    roles = roles.at[attacker_idx].set(ROLE_ATTACKER)
    positions = positions.at[attacker_idx].set(ball_pos)

    # Defenders: robots closest to own goal (excluding GK and attacker)
    d_to_goal = jnp.sqrt(jnp.sum((own_pos - own_goal_pos[None, :]) ** 2, axis=-1))
    # Mask GK and attacker
    d_to_goal = d_to_goal.at[0].set(1e10)
    d_to_goal = d_to_goal.at[attacker_idx].set(1e10)

    # Up to 2 defenders
    n_def = jnp.minimum(n_robots - 2, 2)

    def assign_defender(i):
        """Assign i-th defender."""
        idx = i
        defense_y = (-1.0 + i * 2.0) * field_half_wid * 0.3
        defense_x = own_goal_pos[0] + jnp.sign(own_goal_pos[0]) * (-1.5)
        return jnp.array([defense_x, defense_y])

    for i in range(min(2, n_robots - 2)):
        def_idx_offset = i
        # Simple: robots 1,2 (after GK) that aren't attacker become defenders
        candidate = jnp.where(1 + i >= attacker_idx, 2 + i, 1 + i)
        candidate = jnp.clip(candidate, 0, n_robots - 1)
        roles = roles.at[candidate].set(ROLE_DEFENDER)
        defense_y = (-0.5 + i * 1.0)
        defense_x = own_goal_pos[0] + jnp.sign(own_goal_pos[0]) * (-2.0)
        positions = positions.at[candidate].set(jnp.array([defense_x, defense_y]))

    # Remaining: support
    for i in range(n_robots):
        is_assigned = (i == 0) | (i == attacker_idx)
        for j in range(min(2, n_robots - 2)):
            candidate = jnp.where(1 + j >= attacker_idx, 2 + j, 1 + j)
            is_assigned = is_assigned | (i == candidate)
        roles = jnp.where(
            ~is_assigned & (roles[i] == 0) & (i > 0),
            roles.at[i].set(ROLE_SUPPORT),
            roles,
        )
        # Support positions: spread around ball
        sup_x = ball_pos[0] + jnp.sign(opp_goal_pos[0]) * (-1.5)
        sup_y = (-2.0 + i * 1.0)
        positions = jnp.where(
            ~is_assigned & (i > 0),
            positions.at[i].set(jnp.array([sup_x, sup_y])),
            positions,
        )

    return roles, positions


@functools.partial(jax.jit, static_argnums=(0,))
def assign_roles_defense(
    n_robots: int,
    own_pos: jnp.ndarray,
    ball_pos: jnp.ndarray,
    opp_goal_pos: jnp.ndarray,
    own_goal_pos: jnp.ndarray,
    field_half_len: float,
    field_half_wid: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Assign roles for defensive play."""
    roles = jnp.zeros(n_robots, dtype=jnp.int32)
    positions = jnp.zeros((n_robots, 2), dtype=jnp.float32)

    # Robot 0: Goalkeeper
    roles = roles.at[0].set(ROLE_GOALKEEPER)
    positions = positions.at[0].set(own_goal_pos)

    # Most robots are defenders in defense mode
    for i in range(1, min(n_robots, 4)):
        roles = roles.at[i].set(ROLE_DEFENDER)
        # Defense arc positions
        angle = -0.6 + i * 0.4
        defense_r = 2.0
        defense_x = own_goal_pos[0] + jnp.sign(own_goal_pos[0]) * (-defense_r * jnp.cos(angle))
        defense_y = defense_r * jnp.sin(angle)
        positions = positions.at[i].set(jnp.array([defense_x, defense_y]))

    # One robot goes toward ball
    if n_robots > 2:
        roles = roles.at[1].set(ROLE_ATTACKER)
        positions = positions.at[1].set(ball_pos)

    # Remaining: support
    for i in range(4, n_robots):
        roles = roles.at[i].set(ROLE_SUPPORT)
        positions = positions.at[i].set(jnp.array([0.0, -2.0 + i * 0.8]))

    return roles, positions


# ======================================================================
# Coach step
# ======================================================================

@functools.partial(jax.jit, static_argnums=(6, 7))
def coach_step(
    ball_pos: jnp.ndarray,
    ball_vel: jnp.ndarray,
    own_pos: jnp.ndarray,       # (N, 2)
    opp_pos: jnp.ndarray,       # (N, 2)
    own_goal_pos: jnp.ndarray,
    opp_goal_pos: jnp.ndarray,
    game_state: int,
    n_robots: int,
    field_half_len: float,
    field_half_wid: float,
    coach_state: CoachState,
) -> tuple[jnp.ndarray, jnp.ndarray, CoachState]:
    """Run one coach decision step.

    Returns:
        (role_assignments (N,), role_positions (N, 2), new_coach_state)
    """
    # Select play
    new_play = select_play(
        ball_pos, ball_vel, own_pos, opp_pos,
        own_goal_pos, opp_goal_pos, game_state, coach_state.play_id,
    )

    # Assign roles based on play
    attack_roles, attack_pos = assign_roles_attack(
        n_robots, own_pos, ball_pos, opp_goal_pos, own_goal_pos,
        field_half_len, field_half_wid,
    )
    defense_roles, defense_pos = assign_roles_defense(
        n_robots, own_pos, ball_pos, opp_goal_pos, own_goal_pos,
        field_half_len, field_half_wid,
    )

    is_attack = (new_play == PLAY_NORMAL_ATTACK) | (new_play == PLAY_KICKOFF_ATTACK) | \
                (new_play == PLAY_FREE_KICK_ATTACK) | (new_play == PLAY_PENALTY_ATTACK)

    roles = jnp.where(is_attack, attack_roles, defense_roles)
    positions = jnp.where(is_attack, attack_pos, defense_pos)

    # Stop / halt: everyone stops
    is_stop = (new_play == PLAY_STOP) | (new_play == PLAY_HALT)
    roles = jnp.where(is_stop, coach_state.role_assignments, roles)
    positions = jnp.where(is_stop, own_pos, positions)  # stay in place

    new_coach_state = coach_state.replace(
        play_id=new_play,
        role_assignments=roles,
        role_positions=positions,
        play_timer=jnp.where(
            new_play != coach_state.play_id,
            jnp.int32(0),
            coach_state.play_timer + 1,
        ),
    )

    return roles, positions, new_coach_state  # type: ignore[return-value]
