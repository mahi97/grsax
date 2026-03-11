#!/usr/bin/env python3
"""PPO training example: train a velocity-control policy on the VelocityEnv."""

import jax
import jax.numpy as jnp

from grsax.envs.centralized import VelocityEnv
from grsax.training.ppo import make_ppo_train, PPOConfig


def main():
    env = VelocityEnv()
    print(f"Environment: VelocityEnv")
    print(f"  obs_size:    {env.obs_size}")
    print(f"  action_size: {env.action_size}")

    # Small config for a quick demo run
    config = PPOConfig(
        n_envs=4,
        n_steps=32,
        n_epochs=2,
        n_minibatches=2,
        total_timesteps=4096,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coeff=0.01,
        hidden_dims=(64, 64),
    )

    num_updates = config.total_timesteps // (config.n_envs * config.n_steps)
    print(f"\nPPO Config:")
    print(f"  n_envs:           {config.n_envs}")
    print(f"  n_steps:          {config.n_steps}")
    print(f"  total_timesteps:  {config.total_timesteps}")
    print(f"  num_updates:      {num_updates}")
    print(f"  hidden_dims:      {config.hidden_dims}")

    # Build the training function (returned function is JIT-compiled)
    train_fn = make_ppo_train(env, config)

    print("\nStarting PPO training...")
    result = train_fn(jax.random.PRNGKey(0))

    # Extract metrics
    metrics = result["metrics"]
    mean_rewards = metrics["mean_reward"]

    print(f"\nTraining complete!")
    print(f"  Updates performed: {len(mean_rewards)}")
    print(f"  First reward:  {mean_rewards[0]:.4f}")
    print(f"  Final reward:  {mean_rewards[-1]:.4f}")

    # For larger-scale training, increase n_envs and total_timesteps:
    # config = PPOConfig(n_envs=1024, total_timesteps=10_000_000)


if __name__ == "__main__":
    main()
