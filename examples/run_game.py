#!/usr/bin/env python3
"""Full game simulation with coach, roles, and referee."""

# pyright: reportAttributeAccessIssue=false
# (chex.dataclass .replace() method)

import jax
import jax.numpy as jnp

from grsax.config import make_config
from grsax.physics.world import create_world, reset_world
from grsax.physics.engine import make_step_fn
from grsax.physics.state import make_robot_command
from grsax.coach.core import make_coach_state, coach_step
from grsax.roles.core import dispatch_role, make_role_state, ROLE_GOALKEEPER
from grsax.autoref.referee import make_referee_state, referee_step
from grsax.skills.core import make_skill_state


def main():
    # --- Setup ---
    cfg = make_config(robots_per_team=5)
    sim, cfg = create_world(cfg)
    sim = reset_world(cfg, jax.random.PRNGKey(0))
    step_fn = make_step_fn(cfg)

    n = cfg.game.robots_per_team
    field_half_len = cfg.field.length / 2.0
    field_half_wid = cfg.field.width / 2.0
    goal_width = cfg.field.goal_width
    penalty_depth = cfg.field.penalty_depth

    print(f"Game setup: {n}v{n} on {cfg.field.length}x{cfg.field.width}m field")

    # --- Initialize coach, referee, and per-robot role states ---
    blue_coach = make_coach_state(n)
    ref_state = make_referee_state()
    blue_role_states = [make_role_state(role_id=0) for _ in range(n)]

    own_goal_pos = jnp.array([-field_half_len, 0.0])
    opp_goal_pos = jnp.array([field_half_len, 0.0])

    print("\nRunning 200-step game simulation...")
    goals_blue = 0
    goals_yellow = 0

    for step_i in range(200):
        ball_pos = sim.ball.pos[:2]
        ball_vel = sim.ball.vel[:2]
        blue_pos = sim.blue.pos[:n, :2]  # (n, 2) — only active robots
        yellow_pos = sim.yellow.pos[:n, :2]

        # --- Coach: assign roles ---
        roles, positions, blue_coach = coach_step(
            ball_pos, ball_vel,
            blue_pos, yellow_pos,
            own_goal_pos, opp_goal_pos,
            game_state=2,  # RUNNING
            n_robots=n,
            field_half_len=field_half_len,
            field_half_wid=field_half_wid,
            coach_state=blue_coach,
        )

        # --- Execute roles for each blue robot ---
        blue_cmd = make_robot_command(16)
        for i in range(n):
            robot_pos = blue_pos[i]
            robot_vel = sim.blue.vel[i, :2]
            robot_orient = sim.blue.orientation[i]
            has_contact = jnp.linalg.norm(ball_pos - robot_pos) < 0.15
            role_id = roles[i]

            output, blue_role_states[i] = dispatch_role(
                role_id=role_id,
                robot_pos=robot_pos,
                robot_vel=robot_vel,
                robot_orient=robot_orient,
                ball_pos=ball_pos,
                ball_vel=ball_vel,
                has_contact=has_contact,
                own_goal_pos=own_goal_pos,
                opp_goal_pos=opp_goal_pos,
                assigned_pos=positions[i],
                max_vel=cfg.blue_robot.vel_abs_max,
                max_accel=cfg.blue_robot.acc_speedup_abs_max,
                max_kick_speed=cfg.blue_robot.max_linear_kick_speed,
                goal_width=goal_width,
                penalty_depth=penalty_depth,
                field_half_len=field_half_len,
                role_state=blue_role_states[i],
            )

            # Apply commands
            blue_cmd = blue_cmd.replace(
                vx=blue_cmd.vx.at[i].set(output.vx),
                vy=blue_cmd.vy.at[i].set(output.vy),
                vw=blue_cmd.vw.at[i].set(output.vw),
                kick_speed=blue_cmd.kick_speed.at[i].set(output.kick_speed),
            )

        # --- Yellow team: simple idle ---
        yellow_cmd = make_robot_command(16)

        # --- Physics step ---
        sim = step_fn(sim, blue_cmd, yellow_cmd)

        # --- Referee ---
        ref_state = referee_step(
            sim, ref_state,
            field_half_len=field_half_len,
            field_half_wid=field_half_wid,
            goal_width=goal_width,
            goal_depth=0.18,
            penalty_depth=penalty_depth,
            robot_radius=cfg.blue_robot.radius,
            max_ball_speed=cfg.game.max_ball_speed,
            crash_speed=1.5,
        )

        if step_i % 50 == 0:
            print(f"  Step {step_i:3d}: ball=({ball_pos[0]:.2f}, {ball_pos[1]:.2f}), "
                  f"ref_state={ref_state.game_state}")

    print(f"\nSimulation complete.")
    print(f"  Final ball position: ({sim.ball.pos[0]:.2f}, {sim.ball.pos[1]:.2f})")
    print(f"  Referee state: {ref_state.game_state}")
    print(f"  Goals scored (blue): {ref_state.goals_blue}")


if __name__ == "__main__":
    main()
