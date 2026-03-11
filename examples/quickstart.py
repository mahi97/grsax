#!/usr/bin/env python3
"""Quick-start example: create an RL environment, reset, step, and vectorize."""

import jax
import jax.numpy as jnp

import grsax
from grsax.envs.centralized import VelocityEnv


def main():
    # 1. Create environment and parameters
    env = VelocityEnv()
    params = env.default_params()
    key = jax.random.PRNGKey(42)

    print(f"Action size: {env.action_size}")
    print(f"Obs size:    {env.obs_size}")

    # 2. Reset the environment
    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key, params)
    print(f"\nAfter reset:")
    print(f"  obs shape: {obs.shape}")
    print(f"  ball pos:  {state.sim.ball.pos}")

    # 3. Step with random actions
    key, act_key = jax.random.split(key)
    action = jax.random.uniform(act_key, (env.action_size,), minval=-1.0, maxval=1.0)
    obs, state, reward, done, info = env.step(key, state, action, params)
    print(f"\nAfter step:")
    print(f"  reward: {reward:.4f}")
    print(f"  done:   {done}")

    # 4. Run a full episode
    def run_episode(key):
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key, params)

        def step_fn(carry, _):
            obs, state, key = carry
            key, act_key, step_key = jax.random.split(key, 3)
            action = jax.random.uniform(act_key, (env.action_size,), minval=-1.0, maxval=1.0)
            obs, state, reward, done, _ = env.step(step_key, state, action, params)
            return (obs, state, key), reward

        (_, final_state, _), rewards = jax.lax.scan(step_fn, (obs, state, key), None, length=100)
        return jnp.sum(rewards), final_state.step_count

    total_reward, steps = jax.jit(run_episode)(key)
    print(f"\nEpisode (100 steps):")
    print(f"  total reward: {total_reward:.4f}")
    print(f"  step count:   {steps}")

    # 5. Vectorize across multiple environments
    n_parallel = 8
    keys = jax.random.split(jax.random.PRNGKey(0), n_parallel)
    batch_run = jax.vmap(jax.jit(run_episode))
    rewards, step_counts = batch_run(keys)
    print(f"\n{n_parallel} parallel episodes:")
    print(f"  rewards: {rewards}")
    print(f"  mean reward: {jnp.mean(rewards):.4f}")


if __name__ == "__main__":
    main()
