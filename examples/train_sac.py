#!/usr/bin/env python3
"""SAC training example: off-policy training with a replay buffer."""

import jax
import jax.numpy as jnp

from grsax.envs.centralized import VelocityEnv
from grsax.training.sac import make_sac_train, SACConfig, add_to_buffer


def main():
    env = VelocityEnv()
    params = env.default_params()
    print(f"Environment: VelocityEnv")
    print(f"  obs_size:    {env.obs_size}")
    print(f"  action_size: {env.action_size}")

    config = SACConfig(
        lr_actor=3e-4,
        lr_critic=3e-4,
        gamma=0.99,
        tau=0.005,
        buffer_size=10_000,
        batch_size=64,
        warmup_steps=200,
        n_envs=2,
        total_timesteps=2000,
        hidden_dims=(64, 64),
    )

    print(f"\nSAC Config:")
    print(f"  buffer_size:      {config.buffer_size}")
    print(f"  batch_size:       {config.batch_size}")
    print(f"  warmup_steps:     {config.warmup_steps}")
    print(f"  total_timesteps:  {config.total_timesteps}")

    # Build SAC functions
    init_fn, update_fn, select_action_fn = make_sac_train(env, config)

    # Initialize SAC state
    key = jax.random.PRNGKey(42)
    sac_state = init_fn(key)
    print("\nSAC state initialized.")

    # Reset environment
    key, reset_key = jax.random.split(key)
    reset_keys = jax.random.split(reset_key, config.n_envs)
    obs_batch, env_states = jax.vmap(lambda k: env.reset(k, params))(reset_keys)

    total_steps = 0
    episode_rewards = jnp.zeros(config.n_envs)
    completed_episodes = 0

    print("\nStarting SAC training loop...")
    while total_steps < config.total_timesteps:
        # Select action
        sac_state, actions = select_action_fn(
            sac_state, obs_batch, deterministic=False,
        )

        # Step each parallel environment
        key, step_key = jax.random.split(key)
        step_keys = jax.random.split(step_key, config.n_envs)
        next_obs, next_states, rewards, dones, infos = jax.vmap(
            lambda k, s, a: env.step(k, s, a, params)
        )(step_keys, env_states, actions)

        # Store transitions in replay buffer
        sac_state = sac_state._replace(
            buffer=add_to_buffer(
                sac_state.buffer, obs_batch, actions, rewards, next_obs, dones,
            )
        )

        # Update step
        episode_rewards = episode_rewards + rewards
        total_steps += config.n_envs

        # Update networks (after warmup)
        if total_steps >= config.warmup_steps:
            sac_state, metrics = update_fn(sac_state)

        # Handle episode resets
        any_done = jnp.any(dones)
        if any_done:
            completed_episodes += int(jnp.sum(dones))
            mean_ep_reward = jnp.mean(episode_rewards * dones)
            episode_rewards = episode_rewards * (1 - dones)  # reset finished episodes

        obs_batch = next_obs
        env_states = next_states

        if total_steps % 500 == 0:
            print(f"  Step {total_steps}/{config.total_timesteps}, "
                  f"episodes: {completed_episodes}")

    print(f"\nTraining complete! Total steps: {total_steps}")


if __name__ == "__main__":
    main()
