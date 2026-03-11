"""Multi-agent RL environment — per-robot control with shared observations.

API 3: Each robot is an independent agent with ego-centric observations.
Compatible with PettingZoo-style parallel API.
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (chex.dataclass has @dataclass_transform but chex lacks py.typed marker)

from __future__ import annotations

from typing import Any
import jax
import jax.numpy as jnp

from grsax.config import GrsaxConfig, make_config
from grsax.physics.state import RobotCommand, make_robot_command, MAX_ROBOTS_PER_TEAM
from grsax.envs.base import (
    GrsaxEnv, EnvState, EnvParams,
    extract_obs_single_robot, velocity_action_to_command,
    compute_goal_reward, ball_to_goal_reward,
)
from grsax.physics.world import reset_world
from grsax.physics.engine import make_step_fn


class MultiAgentEnv:
    """Multi-agent environment where each robot is a separate agent.

    Actions: dict-like {agent_id: action_array} or stacked (N, 4)
    Observations: dict-like {agent_id: obs_array} or stacked (N, obs_dim)

    For JIT compatibility, we use stacked arrays (N, ...) instead of dicts.
    """

    def __init__(self, cfg: GrsaxConfig | None = None, team: int = 0):
        if cfg is None:
            cfg = make_config()
        self.cfg = cfg
        self.team = team
        self.n_agents = cfg.game.robots_per_team
        self._step_fn = make_step_fn(cfg)

    def default_params(self) -> EnvParams:
        return EnvParams(
            goal_width_half=jnp.float32(self.cfg.field.goal_width / 2.0),
        )

    @property
    def obs_size_per_agent(self) -> int:
        """Observation dimension per agent."""
        n = self.n_agents
        # ball_rel(4) + ego(5) + teammates(4*N) + opponents(4*N)
        return 9 + 8 * n

    @property
    def action_size_per_agent(self) -> int:
        return 4  # [vx, vy, vw, kick_flag]

    def reset(self, key: jax.Array, params: EnvParams) -> tuple[jnp.ndarray, EnvState]:
        """Reset. Returns (obs (N, obs_dim), state)."""
        sim = reset_world(self.cfg, key=key)
        env_state = EnvState(
            sim=sim,
            step_count=jnp.int32(0),
            score_blue=jnp.int32(0),
            score_yellow=jnp.int32(0),
            done=jnp.bool_(False),
        )
        obs = self._get_all_obs(env_state)
        return obs, env_state

    def step(
        self,
        key: jax.Array,
        state: EnvState,
        actions: jnp.ndarray,   # (N, 4)
        params: EnvParams,
    ) -> tuple[jnp.ndarray, EnvState, jnp.ndarray, jnp.ndarray, dict[str, Any]]:
        """Step with per-agent actions.

        Returns:
            obs: (N, obs_dim)
            state: EnvState
            rewards: (N,) per-agent rewards
            done: scalar bool
            info: dict
        """
        own_cmd = velocity_action_to_command(actions, self.n_agents, self.cfg)
        opp_cmd = make_robot_command(n=MAX_ROBOTS_PER_TEAM)

        if self.team == 0:
            blue_cmd, yellow_cmd = own_cmd, opp_cmd
        else:
            blue_cmd, yellow_cmd = opp_cmd, own_cmd

        new_sim = self._step_fn(state.sim, blue_cmd, yellow_cmd)

        # Goal detection
        scored, conceded = compute_goal_reward(
            new_sim.ball.pos,
            self.cfg.field.length / 2.0,
            params.goal_width_half,
            self.cfg.field.goal_depth,
            self.team,
        )

        # Shared reward (all agents get same team reward)
        goal_reward = (
            jnp.where(scored, params.reward_goal_scored, 0.0) +
            jnp.where(conceded, params.reward_goal_conceded, 0.0)
        )
        shaping = params.reward_ball_to_goal * ball_to_goal_reward(
            new_sim.ball.pos, self.cfg.field.length / 2.0, self.team,
        )
        team_reward = params.reward_step + goal_reward + shaping

        # Per-agent individual rewards (optional — ball proximity bonus)
        own = new_sim.blue if self.team == 0 else new_sim.yellow
        ball_xy = new_sim.ball.pos[:2]
        robot_ball_dist = jnp.sqrt(
            jnp.sum((own.pos[:self.n_agents] - ball_xy[None, :]) ** 2, axis=-1)
        )
        # Small bonus for closest robot
        closest = jnp.argmin(robot_ball_dist)
        proximity_bonus = jnp.zeros(self.n_agents).at[closest].set(0.01)

        rewards = jnp.full(self.n_agents, team_reward) + proximity_bonus

        # Done
        new_step_count = state.step_count + 1
        done = (new_step_count >= params.max_steps) | scored | conceded

        # Auto-reset
        k1, _ = jax.random.split(key)
        reset_sim = reset_world(self.cfg, key=k1)
        final_sim = jax.tree.map(
            lambda a, b: jnp.where(done, a, b),
            reset_sim, new_sim,
        )

        new_state = EnvState(
            sim=final_sim,
            step_count=jnp.where(done, jnp.int32(0), new_step_count),
            score_blue=jnp.where(done, jnp.int32(0), state.score_blue),
            score_yellow=jnp.where(done, jnp.int32(0), state.score_yellow),
            done=jnp.bool_(False),
        )

        obs = self._get_all_obs(new_state)

        info = {
            "scored": scored,
            "conceded": conceded,
            "truncated": (new_step_count >= params.max_steps) & ~scored & ~conceded,
        }

        return obs, new_state, rewards, done, info

    def _get_all_obs(self, state: EnvState) -> jnp.ndarray:
        """Get observations for all agents as (N, obs_dim)."""
        def get_single(i):
            return extract_obs_single_robot(
                state.sim, self.team, i, self.n_agents,
            )
        return jax.vmap(get_single)(jnp.arange(self.n_agents))
