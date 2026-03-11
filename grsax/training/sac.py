"""SAC — Soft Actor-Critic in pure JAX.

Off-policy algorithm with:
- Twin Q-networks (clipped double-Q)
- Automatic entropy temperature tuning
- Replay buffer (ring buffer in JAX arrays)
- Target network soft updates
"""

# pyright: reportArgumentType=false, reportReturnType=false
# (flax .apply() returns FrozenVariableDict | Any, optax returns Params type)

from __future__ import annotations

from typing import Any, NamedTuple
from functools import partial

import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from flax.training.train_state import TrainState
import distrax

from grsax.training.networks import Actor, DoubleCritic


class SACConfig(NamedTuple):
    """SAC hyperparameters."""
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005           # target network soft update rate
    init_alpha: float = 0.2      # initial entropy temperature
    auto_alpha: bool = True      # automatic temperature tuning
    buffer_size: int = 100_000
    batch_size: int = 256
    warmup_steps: int = 1000
    n_envs: int = 16
    total_timesteps: int = 1_000_000
    gradient_steps: int = 1      # gradient updates per env step
    hidden_dims: tuple = (256, 256)


class ReplayBuffer(NamedTuple):
    """Ring buffer for off-policy replay."""
    obs: jnp.ndarray        # (buffer_size, obs_dim)
    action: jnp.ndarray     # (buffer_size, action_dim)
    reward: jnp.ndarray     # (buffer_size,)
    next_obs: jnp.ndarray   # (buffer_size, obs_dim)
    done: jnp.ndarray       # (buffer_size,)
    ptr: jnp.ndarray        # () int32
    size: jnp.ndarray       # () int32


def make_replay_buffer(buffer_size: int, obs_dim: int, action_dim: int) -> ReplayBuffer:
    return ReplayBuffer(
        obs=jnp.zeros((buffer_size, obs_dim)),
        action=jnp.zeros((buffer_size, action_dim)),
        reward=jnp.zeros(buffer_size),
        next_obs=jnp.zeros((buffer_size, obs_dim)),
        done=jnp.zeros(buffer_size),
        ptr=jnp.int32(0),
        size=jnp.int32(0),
    )


@jax.jit
def add_to_buffer(
    buffer: ReplayBuffer,
    obs: jnp.ndarray,        # (n_envs, obs_dim)
    action: jnp.ndarray,     # (n_envs, action_dim)
    reward: jnp.ndarray,     # (n_envs,)
    next_obs: jnp.ndarray,   # (n_envs, obs_dim)
    done: jnp.ndarray,       # (n_envs,)
) -> ReplayBuffer:
    """Add batch of transitions to replay buffer."""
    n = obs.shape[0]
    indices = (buffer.ptr + jnp.arange(n)) % buffer.obs.shape[0]

    new_obs = buffer.obs.at[indices].set(obs)
    new_action = buffer.action.at[indices].set(action)
    new_reward = buffer.reward.at[indices].set(reward)
    new_next_obs = buffer.next_obs.at[indices].set(next_obs)
    new_done = buffer.done.at[indices].set(done)

    new_ptr = (buffer.ptr + n) % buffer.obs.shape[0]
    new_size = jnp.minimum(buffer.size + n, buffer.obs.shape[0])

    return ReplayBuffer(
        obs=new_obs, action=new_action, reward=new_reward,
        next_obs=new_next_obs, done=new_done,
        ptr=new_ptr, size=new_size,
    )


@partial(jax.jit, static_argnums=(2,))
def sample_from_buffer(
    buffer: ReplayBuffer,
    key: jax.Array,
    batch_size: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample random batch from replay buffer."""
    idx = jax.random.randint(key, (batch_size,), 0, buffer.size)
    return (
        buffer.obs[idx],
        buffer.action[idx],
        buffer.reward[idx],
        buffer.next_obs[idx],
        buffer.done[idx],
    )


def make_sac_train(env, config: SACConfig):
    """Create SAC training function.

    Unlike PPO, SAC requires a training loop with environment interaction
    interleaved with gradient updates. Returns a step function.

    Returns:
        init_fn(key) → sac_state
        step_fn(sac_state, obs, env_states) → (sac_state, new_obs, new_env_states, info)
    """

    class SACState(NamedTuple):
        actor_state: TrainState
        critic_state: TrainState
        target_critic_params: Any
        log_alpha: jnp.ndarray
        alpha_opt_state: Any
        buffer: ReplayBuffer
        key: jax.Array
        step: jnp.ndarray  # () int32

    def init(key: jax.Array) -> SACState:
        key, actor_key, critic_key = jax.random.split(key, 3)
        dummy_obs = jnp.zeros(env.obs_size)
        dummy_action = jnp.zeros(env.action_size)

        actor = Actor(hidden_dims=config.hidden_dims, action_dim=env.action_size)
        critic = DoubleCritic(hidden_dims=config.hidden_dims)

        actor_params = actor.init(actor_key, dummy_obs)
        critic_params = critic.init(critic_key, dummy_obs, dummy_action)

        actor_tx = optax.adam(config.lr_actor)
        critic_tx = optax.adam(config.lr_critic)

        actor_state = TrainState.create(apply_fn=actor.apply, params=actor_params, tx=actor_tx)
        critic_state = TrainState.create(apply_fn=critic.apply, params=critic_params, tx=critic_tx)

        log_alpha = jnp.log(jnp.float32(config.init_alpha))
        alpha_tx = optax.adam(config.lr_alpha)
        alpha_opt_state = alpha_tx.init(log_alpha)

        buffer = make_replay_buffer(config.buffer_size, env.obs_size, env.action_size)

        return SACState(
            actor_state=actor_state,
            critic_state=critic_state,
            target_critic_params=critic_params,
            log_alpha=log_alpha,
            alpha_opt_state=alpha_opt_state,
            buffer=buffer,
            key=key,
            step=jnp.int32(0),
        )

    @jax.jit
    def update(sac_state: SACState) -> tuple[SACState, dict]:
        """One gradient update step."""
        key = sac_state.key
        key, sample_key, action_key = jax.random.split(key, 3)

        obs, action, reward, next_obs, done = sample_from_buffer(
            sac_state.buffer, sample_key, config.batch_size,
        )

        alpha = jnp.exp(sac_state.log_alpha)
        target_entropy = -env.action_size  # heuristic: -dim(A)

        actor = Actor(hidden_dims=config.hidden_dims, action_dim=env.action_size)
        critic = DoubleCritic(hidden_dims=config.hidden_dims)

        # ── Critic update ──
        # Sample next action from current policy
        next_mean, next_log_std = actor.apply(sac_state.actor_state.params, next_obs)
        next_dist = distrax.MultivariateNormalDiag(next_mean, jnp.exp(next_log_std))
        next_action = next_dist.sample(seed=action_key)
        next_log_prob = next_dist.log_prob(next_action)

        # Target Q
        next_q1, next_q2 = critic.apply(sac_state.target_critic_params, next_obs, next_action)
        next_q = jnp.minimum(next_q1, next_q2) - alpha * next_log_prob
        target_q = reward + config.gamma * (1 - done) * next_q

        def critic_loss_fn(params):
            q1, q2 = critic.apply(params, obs, action)
            loss = ((q1 - target_q) ** 2 + (q2 - target_q) ** 2).mean()
            return loss

        critic_loss, critic_grads = jax.value_and_grad(critic_loss_fn)(
            sac_state.critic_state.params
        )
        new_critic_state = sac_state.critic_state.apply_gradients(grads=critic_grads)

        # ── Actor update ──
        key, actor_sample_key = jax.random.split(key)

        def actor_loss_fn(params):
            mean, log_std = actor.apply(params, obs)
            dist = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
            new_action = dist.sample(seed=actor_sample_key)
            log_prob = dist.log_prob(new_action)
            q1, q2 = critic.apply(new_critic_state.params, obs, new_action)
            q = jnp.minimum(q1, q2)
            loss = (alpha * log_prob - q).mean()
            return loss, log_prob.mean()

        (actor_loss, mean_log_prob), actor_grads = jax.value_and_grad(
            actor_loss_fn, has_aux=True
        )(sac_state.actor_state.params)
        new_actor_state = sac_state.actor_state.apply_gradients(grads=actor_grads)

        # ── Alpha update ──
        def alpha_loss_fn(log_a):
            return -(jnp.exp(log_a) * (mean_log_prob + target_entropy)).mean()

        if config.auto_alpha:
            alpha_loss, alpha_grads = jax.value_and_grad(alpha_loss_fn)(sac_state.log_alpha)
            alpha_tx = optax.adam(config.lr_alpha)
            alpha_updates, new_alpha_opt_state = alpha_tx.update(
                alpha_grads, sac_state.alpha_opt_state,
            )
            new_log_alpha = optax.apply_updates(sac_state.log_alpha, alpha_updates)
        else:
            new_log_alpha = sac_state.log_alpha
            new_alpha_opt_state = sac_state.alpha_opt_state
            alpha_loss = jnp.float32(0.0)

        # ── Target network soft update ──
        new_target_params = jax.tree.map(
            lambda t, s: t * (1 - config.tau) + s * config.tau,
            sac_state.target_critic_params, new_critic_state.params,
        )

        new_sac_state = SACState(
            actor_state=new_actor_state,
            critic_state=new_critic_state,
            target_critic_params=new_target_params,
            log_alpha=new_log_alpha,
            alpha_opt_state=new_alpha_opt_state,
            buffer=sac_state.buffer,
            key=key,
            step=sac_state.step + 1,
        )

        metrics = {
            "critic_loss": critic_loss,
            "actor_loss": actor_loss,
            "alpha": jnp.exp(new_log_alpha),
            "alpha_loss": alpha_loss,
        }

        return new_sac_state, metrics

    @jax.jit
    def select_action(sac_state: SACState, obs: jnp.ndarray, deterministic: bool = False):
        """Select action for environment interaction."""
        key, action_key = jax.random.split(sac_state.key)
        actor = Actor(hidden_dims=config.hidden_dims, action_dim=env.action_size)
        mean, log_std = actor.apply(sac_state.actor_state.params, obs)

        action = jnp.where(
            deterministic,
            mean,
            mean + jnp.exp(log_std) * jax.random.normal(action_key, mean.shape),
        )

        new_state = sac_state._replace(key=key)
        return new_state, action

    return init, update, select_action
