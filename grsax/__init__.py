"""grsax — GPU-accelerated RoboCup SSL simulator in pure JAX.

Quick start::

    import grsax

    # Create config & world
    cfg = grsax.make_config()
    sim, cfg = grsax.create_world(cfg)

    # Step physics
    step = grsax.make_step_fn(cfg)
    sim = step(sim, blue_cmd, yellow_cmd)

    # Or use an RL environment
    env = grsax.VelocityEnv()
    obs, state = env.reset(key, env.default_params())
    obs, state, reward, done, info = env.step(key, state, action, env.default_params())

    # Training
    from grsax.training.ppo import make_ppo_train, PPOConfig
    train_fn = make_ppo_train(env, PPOConfig())
    train_state, metrics = train_fn(key)
"""

__version__ = "0.1.0"

# Convenience imports
from grsax.config import make_config, GrsaxConfig
from grsax.physics.state import SimState, BallState, RobotState, RobotCommand
from grsax.physics.engine import make_step_fn
from grsax.physics.world import create_world, reset_world
from grsax.envs.centralized import VelocityEnv, WheelEnv, SelfPlayEnv
from grsax.envs.multi_agent import MultiAgentEnv
from grsax.scenarios.registry import get_scenario, list_scenarios
