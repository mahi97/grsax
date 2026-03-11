#!/usr/bin/env python3
"""Scenario demo: list, load, and run various built-in training scenarios."""

import jax
import jax.numpy as jnp

from grsax.config import make_config
from grsax.physics.engine import make_step_fn
from grsax.physics.state import make_robot_command
from grsax.scenarios.registry import get_scenario, list_scenarios, apply_scenario


def main():
    cfg = make_config()

    # 1. List all available scenarios
    scenarios = list_scenarios()
    print(f"Available scenarios ({len(scenarios)}):")
    for name in scenarios:
        print(f"  - {name}")

    # 2. Load and run a few scenarios
    step_fn = make_step_fn(cfg)
    n = cfg.game.robots_per_team

    for scenario_name in ["shoot_on_goal", "penalty_kick", "1v1_attack", "full_5v5"]:
        setup = get_scenario(scenario_name, cfg)
        sim = apply_scenario(cfg, setup)

        ball_pos = sim.ball.pos
        blue_active = jnp.sum(sim.blue.active)
        yellow_active = jnp.sum(sim.yellow.active)

        print(f"\n=== {scenario_name} ===")
        print(f"  Ball: ({ball_pos[0]:.2f}, {ball_pos[1]:.2f}, {ball_pos[2]:.4f})")
        print(f"  Blue active:   {int(blue_active)}")
        print(f"  Yellow active: {int(yellow_active)}")
        print(f"  Max steps:     {setup.max_steps}")

        # Run 50 physics steps with zero commands
        blue_cmd = make_robot_command(16)
        yellow_cmd = make_robot_command(16)
        for _ in range(50):
            sim = step_fn(sim, blue_cmd, yellow_cmd)

        print(f"  Ball after 50 steps: ({sim.ball.pos[0]:.2f}, {sim.ball.pos[1]:.2f})")

    # 3. Apply a scenario with custom config (Division B)
    cfg_b = make_config(division="B", robots_per_team=6)
    setup = get_scenario("full_5v5", cfg_b)
    sim = apply_scenario(cfg_b, setup)
    print(f"\n=== Division B full_5v5 ===")
    print(f"  Field: {cfg_b.field.length}x{cfg_b.field.width}m")
    print(f"  Blue active: {int(jnp.sum(sim.blue.active))}")


if __name__ == "__main__":
    main()
