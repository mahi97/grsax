"""PPO — Proximal Policy Optimization in pure JAX.

Fully JIT-compiled training loop. Supports:
- Vectorized environments via vmap
- GAE advantage estimation
- Clipped surrogate objective
- Entropy bonus
- Value function clipping
"""

# pyright: reportArgumentType=false, reportReturnType=false
# (flax .apply() returns FrozenVariableDict | Any, distrax returns generic Array)

from __future__ import annotations

from typing import Any, NamedTuple
from functools import partial

import jax
import jax.numpy as jnp
import optax
import flax.linen as nn
from flax.training.train_state import TrainState
import distrax

from grsax.training.networks import Actor, Critic


class PPOConfig(NamedTuple):
    """PPO hyperparameters."""
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coeff: float = 0.5
    ent_coeff: float = 0.01
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    n_minibatches: int = 4
    n_steps: int = 128          # rollout length
    n_envs: int = 64            # number of parallel envs
    total_timesteps: int = 10_000_000
    anneal_lr: bool = True
    hidden_dims: tuple = (256, 256)


class Transition(NamedTuple):
    """Single transition for PPO rollout buffer."""
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    log_prob: jnp.ndarray
    value: jnp.ndarray


def make_ppo_train(env, config: PPOConfig):
    """Create a fully JIT-compiled PPO training function.

    Args:
        env: GrsaxEnv instance (or any env with reset/step/obs_size/action_size)
        config: PPO hyperparameters

    Returns:
        train_fn(key) → (train_state, metrics)
    """
    n_updates = config.total_timesteps // (config.n_steps * config.n_envs)
    minibatch_size = config.n_steps * config.n_envs // config.n_minibatches

    def train(key: jax.Array):
        # Initialize networks
        key, actor_key, critic_key = jax.random.split(key, 3)
        dummy_obs = jnp.zeros(env.obs_size)

        actor = Actor(hidden_dims=config.hidden_dims, action_dim=env.action_size)
        critic = Critic(hidden_dims=config.hidden_dims)

        actor_params = actor.init(actor_key, dummy_obs)
        critic_params = critic.init(critic_key, dummy_obs)

        # LR schedule
        if config.anneal_lr:
            schedule = optax.linear_schedule(
                config.lr, 0.0, n_updates * config.n_epochs * config.n_minibatches,
            )
        else:
            schedule = config.lr

        tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(schedule, eps=1e-5),
        )

        actor_state = TrainState.create(apply_fn=actor.apply, params=actor_params, tx=tx)
        critic_state = TrainState.create(apply_fn=critic.apply, params=critic_params, tx=tx)

        # Initialize environments
        env_params = env.default_params()
        key, *env_keys = jax.random.split(key, config.n_envs + 1)
        env_keys = jnp.stack(env_keys)
        reset_fn = jax.vmap(env.reset, in_axes=(0, None))
        obs, env_states = reset_fn(env_keys, env_params)

        def _rollout(carry, _):
            """Collect one step across all envs."""
            actor_state, critic_state, obs, env_states, key = carry

            key, action_key, step_key = jax.random.split(key, 3)

            # Get action distribution
            mean, log_std = actor_state.apply_fn(actor_state.params, obs)
            dist = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
            action = dist.sample(seed=action_key)
            log_prob = dist.log_prob(action)

            # Value
            value = critic_state.apply_fn(critic_state.params, obs)

            # Step envs
            step_keys = jax.random.split(step_key, config.n_envs)
            step_fn = jax.vmap(env.step, in_axes=(0, 0, 0, None))
            next_obs, next_env_states, reward, done, info = step_fn(
                step_keys, env_states, action, env_params,
            )

            transition = Transition(
                obs=obs, action=action, reward=reward,
                done=done, log_prob=log_prob, value=value,
            )

            carry = (actor_state, critic_state, next_obs, next_env_states, key)
            return carry, transition

        def _update_epoch(carry, _):
            """One PPO update epoch."""
            actor_state, critic_state, traj, advantages, targets, key = carry

            key, perm_key = jax.random.split(key)
            batch_size = config.n_steps * config.n_envs

            # Shuffle and split into minibatches
            perm = jax.random.permutation(perm_key, batch_size)

            def _update_minibatch(carry, batch_idx):
                actor_state, critic_state = carry
                mb_idx = jax.lax.dynamic_slice(perm, (batch_idx * minibatch_size,), (minibatch_size,))

                mb_obs = traj.obs.reshape(batch_size, -1)[mb_idx]
                mb_action = traj.action.reshape(batch_size, -1)[mb_idx]
                mb_log_prob = traj.log_prob.reshape(batch_size)[mb_idx]
                mb_value = traj.value.reshape(batch_size)[mb_idx]
                mb_advantages = advantages.reshape(batch_size)[mb_idx]
                mb_targets = targets.reshape(batch_size)[mb_idx]

                # Normalize advantages
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                def actor_loss_fn(params):
                    mean, log_std = actor_state.apply_fn(params, mb_obs)
                    dist = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
                    new_log_prob = dist.log_prob(mb_action)
                    entropy = dist.entropy().mean()

                    ratio = jnp.exp(new_log_prob - mb_log_prob)
                    clipped_ratio = jnp.clip(ratio, 1 - config.clip_eps, 1 + config.clip_eps)
                    pg_loss = -jnp.minimum(
                        ratio * mb_advantages,
                        clipped_ratio * mb_advantages,
                    ).mean()

                    return pg_loss - config.ent_coeff * entropy, entropy

                def critic_loss_fn(params):
                    new_value = critic_state.apply_fn(params, mb_obs)
                    # Clipped value loss
                    value_clipped = mb_value + jnp.clip(
                        new_value - mb_value, -config.clip_eps, config.clip_eps,
                    )
                    vf_loss = jnp.maximum(
                        (new_value - mb_targets) ** 2,
                        (value_clipped - mb_targets) ** 2,
                    ).mean() * 0.5

                    return vf_loss * config.vf_coeff

                (actor_loss, entropy), actor_grads = jax.value_and_grad(
                    actor_loss_fn, has_aux=True
                )(actor_state.params)
                critic_loss, critic_grads = jax.value_and_grad(critic_loss_fn)(critic_state.params)

                actor_state = actor_state.apply_gradients(grads=actor_grads)
                critic_state = critic_state.apply_gradients(grads=critic_grads)

                return (actor_state, critic_state), (actor_loss, critic_loss, entropy)

            (actor_state, critic_state), losses = jax.lax.scan(
                _update_minibatch,
                (actor_state, critic_state),
                jnp.arange(config.n_minibatches),
            )

            carry = (actor_state, critic_state, traj, advantages, targets, key)
            return carry, losses

        def _train_step(carry, _):
            """One full PPO iteration: rollout + update."""
            actor_state, critic_state, obs, env_states, key = carry

            # Collect rollout
            (actor_state, critic_state, last_obs, last_env_states, key), traj = jax.lax.scan(
                _rollout,
                (actor_state, critic_state, obs, env_states, key),
                jnp.arange(config.n_steps),
            )

            # GAE
            last_value = critic_state.apply_fn(critic_state.params, last_obs)

            def _gae_step(carry, transition):
                gae, next_value = carry
                done = transition.done
                value = transition.value
                reward = transition.reward

                delta = reward + config.gamma * next_value * (1 - done) - value
                gae = delta + config.gamma * config.gae_lambda * (1 - done) * gae
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _gae_step,
                (jnp.zeros(config.n_envs), last_value),
                traj,
                reverse=True,
            )
            targets = advantages + traj.value

            # Update
            (actor_state, critic_state, _, _, _, key), epoch_losses = jax.lax.scan(
                _update_epoch,
                (actor_state, critic_state, traj, advantages, targets, key),
                jnp.arange(config.n_epochs),
            )

            carry = (actor_state, critic_state, last_obs, last_env_states, key)
            metrics = {
                "actor_loss": epoch_losses[0].mean(),
                "critic_loss": epoch_losses[1].mean(),
                "entropy": epoch_losses[2].mean(),
                "mean_reward": traj.reward.mean(),
            }
            return carry, metrics

        # Main training loop
        (actor_state, critic_state, _, _, _), all_metrics = jax.lax.scan(
            _train_step,
            (actor_state, critic_state, obs, env_states, key),
            jnp.arange(n_updates),
        )

        return {
            "actor_state": actor_state,
            "critic_state": critic_state,
            "metrics": all_metrics,
        }

    return jax.jit(train)
