"""High-level RL environments built on skills, roles, and coach layers.

API 2.1: SkillEnv — agent selects skill + parameters per robot
API 2.2: RoleEnv — agent assigns roles, roles execute skills automatically
API 4:   CoachEnv — agent is the coach (play selection + positioning)
API 5:   HierarchicalEnv — full stack: coach → roles → skills → velocity
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

from typing import Any
import jax
import jax.numpy as jnp
import chex

from grsax.config import GrsaxConfig, make_config
from grsax.physics.state import (
    SimState, RobotCommand, make_robot_command, MAX_ROBOTS_PER_TEAM,
)
from grsax.physics.engine import make_step_fn
from grsax.physics.world import reset_world
from grsax.envs.base import (
    EnvState, EnvParams,
    compute_goal_reward, ball_to_goal_reward,
)
from grsax.skills.core import (
    SkillOutput, SkillState, make_skill_state, make_skill_output,
    goto_point, kick_to_point, receive_ball, dribble_to_point,
    mark_opponent,
)
from grsax.roles.core import (
    RoleState, make_role_state, dispatch_role,
    ROLE_GOALKEEPER, ROLE_ATTACKER, ROLE_DEFENDER, ROLE_SUPPORT,
)
from grsax.coach.core import CoachState, make_coach_state, coach_step


# ======================================================================
# Skill-level environment state
# ======================================================================

@chex.dataclass(frozen=True)
class SkillEnvState:
    """State for skill-level environment."""
    sim: SimState
    step_count: jnp.ndarray     # () int32
    score_blue: jnp.ndarray     # () int32
    score_yellow: jnp.ndarray   # () int32
    skill_states: SkillState   # batched over N robots


# ======================================================================
# Skill Environment (API 2.1)
# ======================================================================

# Skill IDs
SKILL_GOTO = 0
SKILL_KICK = 1
SKILL_RECEIVE = 2
SKILL_DRIBBLE = 3
SKILL_MARK = 4
NUM_SKILLS = 5


class SkillEnv:
    """Skill-level environment — agent selects skill + target per robot.

    Action per robot: [skill_id, target_x, target_y, target_orient]
    - skill_id: integer selecting which skill to execute
    - target_x, target_y: world coordinates for skill target
    - target_orient: orientation parameter

    The skill layer handles low-level velocity generation.
    """

    def __init__(self, cfg: GrsaxConfig | None = None, team: int = 0):
        if cfg is None:
            cfg = make_config()
        self.cfg = cfg
        self.team = team
        self.n = cfg.game.robots_per_team
        self._step_fn = make_step_fn(cfg)

    @property
    def action_size(self) -> int:
        return self.n * 4  # [skill_id, target_x, target_y, target_orient]

    def default_params(self) -> EnvParams:
        return EnvParams(goal_width_half=jnp.float32(self.cfg.field.goal_width / 2.0))

    def reset(self, key: jax.Array, params: EnvParams):
        sim = reset_world(self.cfg, key=key)
        skill_states = jax.tree.map(
            lambda x: jnp.stack([x] * self.n),
            make_skill_state(),
        )
        state = SkillEnvState(
            sim=sim,
            step_count=jnp.int32(0),
            score_blue=jnp.int32(0),
            score_yellow=jnp.int32(0),
            skill_states=skill_states,
        )
        return self._get_obs(state), state

    def step(self, key, state, action, params):
        action = action.reshape(self.n, 4)

        own = state.sim.blue if self.team == 0 else state.sim.yellow
        ball = state.sim.ball
        max_vel = self.cfg.blue_robot.vel_abs_max
        max_accel = self.cfg.blue_robot.acc_speedup_abs_max
        max_kick = self.cfg.blue_robot.max_linear_kick_speed

        # Execute skills for each robot → velocity commands
        def run_robot_skill(i):
            skill_id = jnp.int32(jnp.round(action[i, 0]))
            target = action[i, 1:3]
            target_orient = action[i, 3]

            rpos = own.pos[i]
            rvel = own.vel[i]
            rorient = own.orientation[i]
            contact = own.has_ball_contact[i]

            ss_i = jax.tree.map(lambda x: x[i], state.skill_states)

            # Execute each skill (compute all, select one)
            out_goto = goto_point(rpos, rvel, rorient, target, target_orient, max_vel, max_accel)
            out_kick, ss_kick = kick_to_point(
                rpos, rvel, rorient, ball.pos[:2], ball.vel[:2],
                target, max_vel, max_accel, max_kick, contact, ss_i,
            )
            out_recv = receive_ball(rpos, rvel, rorient, ball.pos[:2], ball.vel[:2], max_vel, max_accel)
            out_drib, ss_drib = dribble_to_point(
                rpos, rvel, rorient, ball.pos[:2], ball.vel[:2],
                target, max_vel, max_accel, contact, ss_i,
            )
            out_mark = mark_opponent(
                rpos, rvel, rorient, target,
                jnp.array([self.cfg.field.length / 2.0 * (-1 if self.team == 0 else 1), 0.0]),
                ball.pos[:2], max_vel, max_accel, 0.5,
            )

            # Select output
            def sel(g, k, r, d, m):
                return jnp.where(skill_id == 0, g,
                    jnp.where(skill_id == 1, k,
                        jnp.where(skill_id == 2, r,
                            jnp.where(skill_id == 3, d, m))))

            output = jax.tree.map(sel, out_goto, out_kick, out_recv, out_drib, out_mark)
            new_ss = jax.tree.map(
                lambda a, b: jnp.where((skill_id == 1) | (skill_id == 3), a, b),
                ss_kick, ss_i,
            )

            return output, new_ss

        outputs, new_skill_states = jax.vmap(run_robot_skill)(jnp.arange(self.n))

        # Convert skill outputs to robot command
        cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)
        cmd = cmd.replace(
            vx=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.vx),
            vy=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.vy),
            vw=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.vw),
            kick_speed=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.kick_speed),
            chip_speed=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.chip_speed),
            dribbler_on=jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.bool_).at[:self.n].set(outputs.dribbler_on),
        )
        opp_cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)

        if self.team == 0:
            new_sim = self._step_fn(state.sim, cmd, opp_cmd)
        else:
            new_sim = self._step_fn(state.sim, opp_cmd, cmd)

        # Standard reward/done
        scored, conceded = compute_goal_reward(
            new_sim.ball.pos, self.cfg.field.length / 2.0,
            params.goal_width_half, self.cfg.field.goal_depth, self.team,
        )
        reward = (
            params.reward_step +
            jnp.where(scored, params.reward_goal_scored, 0.0) +
            jnp.where(conceded, params.reward_goal_conceded, 0.0) +
            params.reward_ball_to_goal * ball_to_goal_reward(
                new_sim.ball.pos, self.cfg.field.length / 2.0, self.team)
        )

        new_step = state.step_count + 1
        done = (new_step >= params.max_steps) | scored | conceded

        k1, _ = jax.random.split(key)
        reset_sim = reset_world(self.cfg, key=k1)
        final_sim = jax.tree.map(lambda a, b: jnp.where(done, a, b), reset_sim, new_sim)

        # Pad skill states to full batch
        full_ss = jax.tree.map(
            lambda x: jnp.zeros((MAX_ROBOTS_PER_TEAM,) + x.shape[1:]).at[:self.n].set(x),
            new_skill_states,
        ) if self.n < MAX_ROBOTS_PER_TEAM else new_skill_states

        new_state = SkillEnvState(
            sim=final_sim,
            step_count=jnp.where(done, jnp.int32(0), new_step),
            score_blue=jnp.where(done, jnp.int32(0), state.score_blue),
            score_yellow=jnp.where(done, jnp.int32(0), state.score_yellow),
            skill_states=full_ss,
        )

        return self._get_obs(new_state), new_state, reward, done, {"scored": scored}

    def _get_obs(self, state):
        from grsax.envs.base import extract_obs_centralized
        return extract_obs_centralized(state.sim, self.team, self.n)


# ======================================================================
# Coach Environment (API 4)
# ======================================================================

@chex.dataclass(frozen=True)
class CoachEnvState:
    """State for coach-level environment."""
    sim: SimState
    step_count: jnp.ndarray     # () int32
    score_blue: jnp.ndarray     # () int32
    score_yellow: jnp.ndarray   # () int32
    coach_state: CoachState
    role_states: RoleState


class CoachEnv:
    """Coach-level environment — agent assigns positions/roles.

    Action: (N * 3,) — per robot: [position_x, position_y, role_hint]
    The coach assigns roles and positions; the role/skill layers execute.

    Decision frequency: every K steps (default 10 = ~6Hz coach decisions).
    """

    def __init__(self, cfg: GrsaxConfig | None = None, team: int = 0, decision_freq: int = 10):
        if cfg is None:
            cfg = make_config()
        self.cfg = cfg
        self.team = team
        self.n = cfg.game.robots_per_team
        self.decision_freq = decision_freq
        self._step_fn = make_step_fn(cfg)

    @property
    def action_size(self) -> int:
        return self.n * 3  # [pos_x, pos_y, role_hint]

    def default_params(self) -> EnvParams:
        return EnvParams(goal_width_half=jnp.float32(self.cfg.field.goal_width / 2.0))

    def reset(self, key, params):
        sim = reset_world(self.cfg, key=key)
        state = CoachEnvState(
            sim=sim,
            step_count=jnp.int32(0),
            score_blue=jnp.int32(0),
            score_yellow=jnp.int32(0),
            coach_state=make_coach_state(self.n),
            role_states=jax.tree.map(lambda x: jnp.stack([x] * self.n), make_role_state()),
        )
        return self._get_obs(state), state

    def step(self, key, state, action, params):
        action = action.reshape(self.n, 3)
        positions = action[:, :2]
        role_hints = jnp.int32(jnp.round(action[:, 2]))

        own = state.sim.blue if self.team == 0 else state.sim.yellow
        ball = state.sim.ball
        rcfg = self.cfg.blue_robot

        # Use role hints as role assignments
        roles = jnp.clip(role_hints, 0, 5)
        # Force robot 0 to be goalkeeper
        roles = roles.at[0].set(ROLE_GOALKEEPER)

        # Execute roles for multiple physics steps
        def inner_step(carry, _):
            sim, role_states = carry

            cur_own = sim.blue if self.team == 0 else sim.yellow

            # Dispatch roles for each robot
            def run_role(i):
                rs_i = jax.tree.map(lambda x: x[i], role_states)
                own_goal_x = self.cfg.field.length / 2.0 * (-1.0 if self.team == 0 else 1.0)
                opp_goal_x = -own_goal_x

                out, new_rs = dispatch_role(
                    roles[i],
                    cur_own.pos[i], cur_own.vel[i], cur_own.orientation[i],
                    ball.pos[:2], ball.vel[:2], cur_own.has_ball_contact[i],
                    jnp.array([own_goal_x, 0.0]),
                    jnp.array([opp_goal_x, 0.0]),
                    positions[i],
                    rcfg.vel_abs_max, rcfg.acc_speedup_abs_max,
                    rcfg.max_linear_kick_speed,
                    self.cfg.field.goal_width,
                    self.cfg.field.penalty_depth,
                    self.cfg.field.length / 2.0,
                    rs_i,
                )
                return out, new_rs

            outputs, new_role_states = jax.vmap(run_role)(jnp.arange(self.n))

            # Build command
            cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)
            cmd = cmd.replace(
                vx=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.vx),
                vy=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.vy),
                vw=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.vw),
                kick_speed=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.kick_speed),
                chip_speed=jnp.zeros(MAX_ROBOTS_PER_TEAM).at[:self.n].set(outputs.chip_speed),
                dribbler_on=jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.bool_).at[:self.n].set(outputs.dribbler_on),
            )
            opp_cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)

            if self.team == 0:
                new_sim = self._step_fn(sim, cmd, opp_cmd)
            else:
                new_sim = self._step_fn(sim, opp_cmd, cmd)

            return (new_sim, new_role_states), None

        (final_sim, final_role_states), _ = jax.lax.scan(
            inner_step,
            (state.sim, state.role_states),
            jnp.arange(self.decision_freq),
        )

        # Reward/done
        scored, conceded = compute_goal_reward(
            final_sim.ball.pos, self.cfg.field.length / 2.0,
            params.goal_width_half, self.cfg.field.goal_depth, self.team,
        )
        reward = (
            params.reward_step * self.decision_freq +
            jnp.where(scored, params.reward_goal_scored, 0.0) +
            jnp.where(conceded, params.reward_goal_conceded, 0.0)
        )

        new_step = state.step_count + self.decision_freq
        done = (new_step >= params.max_steps) | scored | conceded

        k1, _ = jax.random.split(key)
        reset_sim = reset_world(self.cfg, key=k1)
        final_sim2 = jax.tree.map(lambda a, b: jnp.where(done, a, b), reset_sim, final_sim)

        new_state = CoachEnvState(
            sim=final_sim2,
            step_count=jnp.where(done, jnp.int32(0), new_step),
            score_blue=jnp.where(done, jnp.int32(0), state.score_blue),
            score_yellow=jnp.where(done, jnp.int32(0), state.score_yellow),
            coach_state=state.coach_state.replace(
                role_assignments=roles,
                role_positions=positions,
            ),
            role_states=final_role_states,
        )

        return self._get_obs(new_state), new_state, reward, done, {"scored": scored}

    def _get_obs(self, state):
        from grsax.envs.base import extract_obs_centralized
        return extract_obs_centralized(state.sim, self.team, self.n)
