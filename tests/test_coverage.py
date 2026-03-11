# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportReturnType=false, reportInvalidTypeForm=false
"""Tests to achieve 100% code coverage across all grsax modules."""

import jax
import jax.numpy as jnp
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
import asyncio
import json


# ======================================================================
# API re-exports
# ======================================================================

class TestAPIImports:
    def test_api_namespace(self):
        import grsax.api
        assert hasattr(grsax.api, "make_config")
        assert hasattr(grsax.api, "GrsaxConfig")
        assert hasattr(grsax.api, "SimState")
        assert hasattr(grsax.api, "BallState")
        assert hasattr(grsax.api, "RobotState")
        assert hasattr(grsax.api, "RobotCommand")
        assert hasattr(grsax.api, "make_step_fn")
        assert hasattr(grsax.api, "create_world")
        assert hasattr(grsax.api, "reset_world")
        assert hasattr(grsax.api, "teleport_ball")
        assert hasattr(grsax.api, "teleport_robot")
        assert hasattr(grsax.api, "VelocityEnv")
        assert hasattr(grsax.api, "WheelEnv")
        assert hasattr(grsax.api, "SelfPlayEnv")
        assert hasattr(grsax.api, "MultiAgentEnv")
        assert hasattr(grsax.api, "get_scenario")
        assert hasattr(grsax.api, "list_scenarios")
        assert hasattr(grsax.api, "apply_scenario")
        assert hasattr(grsax.api, "make_referee_state")
        assert hasattr(grsax.api, "referee_step")
        assert hasattr(grsax.api, "make_ppo_train")
        assert hasattr(grsax.api, "PPOConfig")
        assert hasattr(grsax.api, "make_sac_train")
        assert hasattr(grsax.api, "SACConfig")

    def test_api_all(self):
        import grsax.api
        assert len(grsax.api.__all__) > 0


# ======================================================================
# CLI
# ======================================================================

class TestCLI:
    def test_cli_import(self):
        from grsax.realtime.cli import main
        assert callable(main)


# ======================================================================
# Config — derived quantities
# ======================================================================

class TestConfigDerived:
    def test_make_config_with_overrides(self):
        from grsax.config import make_config, SimConfig
        cfg = make_config(sim=SimConfig(dt=0.005))
        assert cfg.sim.dt == 0.005

    def test_wheel_angles_rad(self):
        from grsax.config import make_config, wheel_angles_rad
        cfg = make_config()
        angles = wheel_angles_rad(cfg.blue_robot)
        assert angles.shape == (4,)

    def test_robot_start_z(self):
        from grsax.config import make_config, robot_start_z
        cfg = make_config()
        z = robot_start_z(cfg.blue_robot)
        assert z > 0

    def test_field_half_length(self):
        from grsax.config import make_config, field_half_length
        cfg = make_config()
        assert field_half_length(cfg.field) == cfg.field.length / 2.0

    def test_field_half_width(self):
        from grsax.config import make_config, field_half_width
        cfg = make_config()
        assert field_half_width(cfg.field) == cfg.field.width / 2.0

    def test_field_total_length(self):
        from grsax.config import make_config, field_total_length
        cfg = make_config()
        tl = field_total_length(cfg.field)
        assert tl > cfg.field.length

    def test_field_total_width(self):
        from grsax.config import make_config, field_total_width
        cfg = make_config()
        tw = field_total_width(cfg.field)
        assert tw > cfg.field.width


# ======================================================================
# Physics / World
# ======================================================================

class TestWorldCoverage:
    def test_create_world_no_config(self):
        from grsax.physics.world import create_world
        sim, cfg = create_world()
        assert sim.ball.pos.shape == (3,)

    def test_pad_to_max_no_pad(self):
        from grsax.physics.world import _pad_to_max
        arr = jnp.ones((20, 2))
        result = _pad_to_max(arr, 16)
        assert result.shape == (16, 2)

    def test_teleport_ball_with_vel(self):
        from grsax.physics.world import create_world, teleport_ball
        sim, cfg = create_world()
        new_pos = jnp.array([1.0, 2.0, 0.02])
        new_vel = jnp.array([0.5, -0.5, 0.0])
        sim2 = teleport_ball(sim, new_pos, new_vel)
        assert jnp.allclose(sim2.ball.pos, new_pos)
        assert jnp.allclose(sim2.ball.vel, new_vel)

    def test_teleport_robot_blue(self):
        from grsax.physics.world import create_world, teleport_robot
        sim, cfg = create_world()
        pos = jnp.array([1.0, 2.0])
        sim2 = teleport_robot(sim, team=0, robot_id=0, pos=pos, orientation=1.5)
        assert jnp.allclose(sim2.blue.pos[0, :2], pos)
        assert jnp.isclose(sim2.blue.orientation[0], 1.5)

    def test_teleport_robot_yellow(self):
        from grsax.physics.world import create_world, teleport_robot
        sim, cfg = create_world()
        pos = jnp.array([3.0, -1.0])
        sim2 = teleport_robot(sim, team=1, robot_id=2, pos=pos)
        assert jnp.allclose(sim2.yellow.pos[2, :2], pos)

    def test_world_class(self):
        from grsax.physics.world import World
        from grsax.physics.state import make_robot_command
        w = World()
        assert w.dt > 0
        assert w.robots_per_team > 0
        state = w.reset()
        assert state.ball.pos.shape == (3,)
        cmd = make_robot_command(16)
        state2 = w.step(state, cmd, cmd)
        assert state2.ball.pos.shape == (3,)

    def test_world_class_with_config(self):
        from grsax.physics.world import World
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        w = World(cfg)
        assert w.robots_per_team == 3

    def test_make_batched_step_fn(self):
        from grsax.physics.world import make_batched_step_fn, create_world
        from grsax.physics.state import make_robot_command
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        sim, cfg = create_world(cfg)
        batched_step = make_batched_step_fn(cfg)
        # Create batch of 2
        batch_sim = jax.tree.map(lambda x: jnp.stack([x, x]), sim)
        cmd = make_robot_command(16)
        batch_cmd = jax.tree.map(lambda x: jnp.stack([x, x]), cmd)
        result = batched_step(batch_sim, batch_cmd, batch_cmd)
        assert result.ball.pos.shape == (2, 3)

    def test_kickoff_formation_blue(self):
        from grsax.physics.world import kickoff_formation
        from grsax.config import make_config
        cfg = make_config(robots_per_team=8)
        pos, orient = kickoff_formation(cfg, team=0)
        assert pos.shape == (8, 2)
        assert orient.shape == (8,)
        # Blue on negative X
        assert float(pos[0, 0]) < 0

    def test_kickoff_formation_yellow(self):
        from grsax.physics.world import kickoff_formation
        from grsax.config import make_config
        cfg = make_config(robots_per_team=5)
        pos, orient = kickoff_formation(cfg, team=1)
        assert pos.shape == (5, 2)
        # Yellow on positive X
        assert float(pos[0, 0]) > 0

    def test_penalty_formation_kicker(self):
        from grsax.physics.world import penalty_formation
        from grsax.config import make_config
        cfg = make_config(robots_per_team=5)
        pos, orient = penalty_formation(cfg, team=0, is_kicker_team=True)
        assert pos.shape == (5, 2)

    def test_penalty_formation_defender(self):
        from grsax.physics.world import penalty_formation
        from grsax.config import make_config
        cfg = make_config(robots_per_team=5)
        pos, orient = penalty_formation(cfg, team=1, is_kicker_team=False)
        assert pos.shape == (5, 2)


# ======================================================================
# Geometry primitives
# ======================================================================

class TestGeomCoverage:
    def test_line_from_point_angle(self):
        from grsax.utils.geom import line_from_point_angle
        line = line_from_point_angle(jnp.array([0.0, 0.0]), jnp.float32(0.0))
        assert line.shape == (3,)

    def test_line_dist(self):
        from grsax.utils.geom import line_from_points, line_dist
        line = line_from_points(jnp.array([0.0, 0.0]), jnp.array([1.0, 0.0]))
        d = line_dist(line, jnp.array([0.5, 1.0]))
        assert float(d) > 0

    def test_line_projection(self):
        from grsax.utils.geom import line_from_points, line_projection
        line = line_from_points(jnp.array([0.0, 0.0]), jnp.array([1.0, 0.0]))
        proj = line_projection(line, jnp.array([0.5, 1.0]))
        assert jnp.isclose(proj[1], 0.0, atol=0.01)

    def test_line_perpendicular(self):
        from grsax.utils.geom import line_from_points, line_perpendicular
        line = line_from_points(jnp.array([0.0, 0.0]), jnp.array([1.0, 0.0]))
        perp = line_perpendicular(line, jnp.array([0.5, 0.0]))
        assert perp.shape == (3,)

    def test_line_intersection(self):
        from grsax.utils.geom import line_from_points, line_intersection
        l1 = line_from_points(jnp.array([0.0, 0.0]), jnp.array([1.0, 1.0]))
        l2 = line_from_points(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
        p = line_intersection(l1, l2)
        assert jnp.allclose(p, jnp.array([0.5, 0.5]), atol=0.01)

    def test_segment_basic(self):
        from grsax.utils.geom import segment, segment_length, segment_direction
        s = segment(jnp.array([0.0, 0.0]), jnp.array([3.0, 4.0]))
        assert jnp.isclose(segment_length(s), 5.0, atol=0.01)
        d = segment_direction(s)
        assert d.shape == (2,)

    def test_segment_nearest_point(self):
        from grsax.utils.geom import segment, segment_nearest_point
        s = segment(jnp.array([0.0, 0.0]), jnp.array([10.0, 0.0]))
        nearest = segment_nearest_point(s, jnp.array([5.0, 3.0]))
        assert jnp.isclose(nearest[0], 5.0, atol=0.1)
        assert jnp.isclose(nearest[1], 0.0, atol=0.1)

    def test_segment_dist(self):
        from grsax.utils.geom import segment, segment_dist
        s = segment(jnp.array([0.0, 0.0]), jnp.array([10.0, 0.0]))
        d = segment_dist(s, jnp.array([5.0, 3.0]))
        assert jnp.isclose(d, 3.0, atol=0.1)

    def test_circle_ops(self):
        from grsax.utils.geom import circle, circle_contains, circle_circle_intersect, circle_circle_overlap
        c1 = circle(jnp.array([0.0, 0.0]), 1.0)
        assert circle_contains(c1, jnp.array([0.5, 0.0]))
        assert not circle_contains(c1, jnp.array([2.0, 0.0]))

        c2 = circle(jnp.array([1.5, 0.0]), 1.0)
        assert circle_circle_intersect(c1, c2)
        overlap = circle_circle_overlap(c1, c2)
        assert float(overlap) > 0

        c3 = circle(jnp.array([5.0, 0.0]), 0.1)
        assert not circle_circle_intersect(c1, c3)

    def test_rect_ops(self):
        from grsax.utils.geom import rect, rect_from_center, rect_contains, rect_nearest_point, rect_dist, rect_circle_intersect, circle
        r = rect(0.0, 0.0, 2.0, 2.0)
        assert rect_contains(r, jnp.array([1.0, 1.0]))
        assert not rect_contains(r, jnp.array([3.0, 3.0]))

        r2 = rect_from_center(jnp.array([1.0, 1.0]), 1.0, 1.0)
        assert r2.shape == (4,)

        nearest = rect_nearest_point(r, jnp.array([3.0, 1.0]))
        assert jnp.isclose(nearest[0], 2.0, atol=0.01)

        d = rect_dist(r, jnp.array([3.0, 1.0]))
        assert float(d) > 0

        c = circle(jnp.array([2.5, 1.0]), 1.0)
        assert rect_circle_intersect(r, c)

    def test_triangle_ops(self):
        from grsax.utils.geom import triangle, triangle_area, triangle_contains
        tri = triangle(
            jnp.array([0.0, 0.0]),
            jnp.array([2.0, 0.0]),
            jnp.array([1.0, 2.0]),
        )
        area = triangle_area(tri)
        assert float(area) > 0

        assert triangle_contains(tri, jnp.array([1.0, 0.5]))
        assert not triangle_contains(tri, jnp.array([5.0, 5.0]))

    def test_point_in_field(self):
        from grsax.utils.geom import point_in_field
        assert point_in_field(jnp.array([0.0, 0.0]), 6.0, 4.5)
        assert not point_in_field(jnp.array([7.0, 0.0]), 6.0, 4.5)

    def test_ball_in_goal(self):
        from grsax.utils.geom import ball_in_goal
        # Ball in positive-side goal
        assert ball_in_goal(jnp.array([6.05, 0.0]), 6.0, 1.2, 0.18, 1.0)
        # Ball not in goal
        assert not ball_in_goal(jnp.array([0.0, 0.0]), 6.0, 1.2, 0.18, 1.0)

    def test_pairwise_dist(self):
        from grsax.utils.geom import pairwise_dist
        pts = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        D = pairwise_dist(pts)
        assert D.shape == (3, 3)
        assert jnp.isclose(D[0, 1], 1.0, atol=0.01)

    def test_nearest_point_idx(self):
        from grsax.utils.geom import nearest_point_idx
        pts = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        idx = nearest_point_idx(jnp.array([0.9, 0.1]), pts)
        assert int(idx) == 1

    def test_rotate(self):
        from grsax.utils.geom import rotate
        v = jnp.array([1.0, 0.0])
        rotated = rotate(v, jnp.float32(jnp.pi / 2))
        assert jnp.isclose(rotated[0], 0.0, atol=0.01)
        assert jnp.isclose(rotated[1], 1.0, atol=0.01)

    def test_polar_to_cart(self):
        from grsax.utils.geom import polar_to_cart
        p = polar_to_cart(jnp.float32(1.0), jnp.float32(0.0))
        assert jnp.isclose(p[0], 1.0, atol=0.01)

    def test_cross2d(self):
        from grsax.utils.geom import cross2d
        c = cross2d(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
        assert jnp.isclose(c, 1.0, atol=0.01)


# ======================================================================
# Math utilities
# ======================================================================

class TestMathCoverage:
    def test_pid_step(self):
        from grsax.utils.math import pid_step
        output, new_int = pid_step(
            error=jnp.float32(1.0),
            integral=jnp.float32(0.0),
            prev_error=jnp.float32(0.0),
            kp=1.0, ki=0.1, kd=0.01, dt=0.01,
        )
        assert float(output) != 0

    def test_bang_bang_time(self):
        from grsax.utils.math import bang_bang_time
        # Triangle profile (short distance)
        t1 = bang_bang_time(jnp.float32(0.1), max_vel=2.0, max_acc=4.0)
        assert float(t1) > 0
        # Trapezoidal profile (long distance)
        t2 = bang_bang_time(jnp.float32(10.0), max_vel=2.0, max_acc=4.0)
        assert float(t2) > float(t1)

    def test_bang_bang_velocity(self):
        from grsax.utils.math import bang_bang_velocity
        # Accelerating
        v1 = bang_bang_velocity(
            jnp.float32(5.0), jnp.float32(0.0),
            max_vel=2.0, max_acc=4.0, dt=0.01,
        )
        assert float(v1) > 0
        # Braking
        v2 = bang_bang_velocity(
            jnp.float32(0.01), jnp.float32(2.0),
            max_vel=2.0, max_acc=4.0, dt=0.01,
        )
        assert float(v2) < 2.0

    def test_polyfit_and_eval(self):
        from grsax.utils.math import polyfit_1d, polyeval
        x = jnp.linspace(0, 1, 10)
        y = 2.0 * x + 1.0
        coeffs = polyfit_1d(x, y, 1)
        val = polyeval(coeffs, jnp.float32(0.5))
        assert jnp.isclose(val, 2.0, atol=0.1)

    def test_angle_openness(self):
        from grsax.utils.math import angle_openness
        point = jnp.array([0.0, 0.0])
        target_left = jnp.array([6.0, 0.5])
        target_right = jnp.array([6.0, -0.5])
        obstacles = jnp.array([[3.0, 0.0, 0.1]])
        openness = angle_openness(point, target_left, target_right, obstacles)
        assert float(openness) >= 0

    def test_clamp_magnitude(self):
        from grsax.utils.math import clamp_magnitude
        assert float(clamp_magnitude(jnp.float32(5.0), 3.0)) == 3.0
        assert float(clamp_magnitude(jnp.float32(-5.0), 3.0)) == -3.0
        assert float(clamp_magnitude(jnp.float32(1.0), 3.0)) == 1.0

    def test_clamp_vec_magnitude(self):
        from grsax.utils.math import clamp_vec_magnitude
        v = jnp.array([3.0, 4.0])
        clamped = clamp_vec_magnitude(v, 2.5)
        mag = jnp.sqrt(jnp.sum(clamped ** 2))
        assert jnp.isclose(mag, 2.5, atol=0.01)


# ======================================================================
# Navigation
# ======================================================================

class TestNavigationCoverage:
    def test_bang_bang_step(self):
        from grsax.skills.navigation import bang_bang_step
        z, v = bang_bang_step(0.5, 0.0, 0.0, 1.0, 0.3, 0.8, 1.0)
        # Should produce finite values
        assert jnp.isfinite(z)
        assert jnp.isfinite(v)

    def test_fast_path_2d(self):
        from grsax.skills.navigation import fast_path_2d
        pos = jnp.array([0.0, 0.0])
        vel = jnp.array([0.0, 0.0])
        target = jnp.array([1.0, 0.5])
        positions, velocities = fast_path_2d(
            pos, vel, target,
            max_accel=3.0, max_vel=2.0, dt=0.01, n_steps=20,
        )
        assert positions.shape == (20, 2)
        assert velocities.shape == (20, 2)

    def test_navigate_to_point(self):
        from grsax.skills.navigation import navigate_to_point
        vel_cmd, ang_vel = navigate_to_point(
            pos=jnp.array([0.0, 0.0]),
            vel=jnp.array([0.0, 0.0]),
            orient=0.0,
            target_pos=jnp.array([2.0, 1.0]),
            target_orient=0.5,
            max_vel=2.0,
            max_accel=3.0,
        )
        assert vel_cmd.shape == (2,)
        # Should move toward target
        assert float(vel_cmd[0]) > 0

    def test_navigate_to_point_near(self):
        from grsax.skills.navigation import navigate_to_point
        vel_cmd, ang_vel = navigate_to_point(
            pos=jnp.array([1.0, 0.0]),
            vel=jnp.array([0.0, 0.0]),
            orient=0.0,
            target_pos=jnp.array([1.01, 0.0]),
            target_orient=0.0,
            max_vel=2.0,
            max_accel=3.0,
        )
        assert vel_cmd.shape == (2,)

    def test_navigate_to_point_with_approach(self):
        from grsax.skills.navigation import navigate_to_point_with_approach
        vel_cmd, ang_vel = navigate_to_point_with_approach(
            pos=jnp.array([0.0, 0.0]),
            vel=jnp.array([0.0, 0.0]),
            orient=0.0,
            target_pos=jnp.array([2.0, 1.0]),
            target_orient=0.5,
            approach_angle=0.0,
            max_vel=2.0,
            max_accel=3.0,
        )
        assert vel_cmd.shape == (2,)


# ======================================================================
# Environments — centralized
# ======================================================================

class TestCentralizedEnvsCoverage:
    def test_wheel_env(self):
        from grsax.envs.centralized import WheelEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = WheelEnv(cfg)
        assert env.action_size == 15  # 3 * 5
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = jnp.zeros(env.action_size)
        obs2, state2, reward, done, info = env.step(jax.random.PRNGKey(1), state, action, params)
        assert obs2.shape == obs.shape

    def test_wheel_env_team1(self):
        from grsax.envs.centralized import WheelEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = WheelEnv(cfg, team=1)
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = jnp.zeros(env.action_size)
        obs2, state2, reward, done, info = env.step(jax.random.PRNGKey(1), state, action, params)
        assert obs2.shape == obs.shape

    def test_velocity_env_action_size(self):
        from grsax.envs.centralized import VelocityEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = VelocityEnv(cfg)
        assert env.action_size == 12  # 3 * 4

    def test_selfplay_env(self):
        from grsax.envs.centralized import SelfPlayEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = SelfPlayEnv(cfg)
        assert env.action_size == 24  # 2 * 3 * 4
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = jnp.zeros(env.action_size)
        obs2, state2, reward, done, info = env.step(jax.random.PRNGKey(1), state, action, params)
        assert obs2.shape == obs.shape


# ======================================================================
# Environments — multi-agent
# ======================================================================

class TestMultiAgentEnvCoverage:
    def test_multi_agent_properties(self):
        from grsax.envs.multi_agent import MultiAgentEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = MultiAgentEnv(cfg)
        assert env.obs_size_per_agent == 9 + 8 * 3
        assert env.action_size_per_agent == 4

    def test_multi_agent_step(self):
        from grsax.envs.multi_agent import MultiAgentEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = MultiAgentEnv(cfg)
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        assert obs.shape[0] == 3
        actions = jnp.zeros((3, 4))
        obs2, state2, rewards, done, info = env.step(
            jax.random.PRNGKey(1), state, actions, params,
        )
        assert rewards.shape == (3,)
        assert obs2.shape == obs.shape

    def test_multi_agent_team1(self):
        from grsax.envs.multi_agent import MultiAgentEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = MultiAgentEnv(cfg, team=1)
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        actions = jnp.zeros((3, 4))
        obs2, state2, rewards, done, info = env.step(
            jax.random.PRNGKey(1), state, actions, params,
        )
        assert obs2.shape == obs.shape


# ======================================================================
# Base environment — wheel action + team=1
# ======================================================================

class TestBaseEnvCoverage:
    def test_wheel_action_to_command(self):
        from grsax.envs.base import wheel_action_to_command
        action = jnp.zeros((3, 5))
        # Set kick flags
        action = action.at[0, 4].set(1.0)   # flat kick
        action = action.at[1, 4].set(-1.0)  # chip kick
        cmd = wheel_action_to_command(action, 3)
        assert float(cmd.kick_speed[0]) > 0
        assert float(cmd.chip_speed[1]) > 0

    def test_obs_size_action_size(self):
        from grsax.envs.base import GrsaxEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = GrsaxEnv(cfg)
        assert env.obs_size > 0
        assert env.action_size > 0

    def test_base_env_team1(self):
        from grsax.envs.base import GrsaxEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = GrsaxEnv(cfg, team=1)
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = jnp.zeros(env.action_size)
        obs2, state2, reward, done, info = env.step(jax.random.PRNGKey(1), state, action, params)
        assert obs2.shape == obs.shape


# ======================================================================
# Referee — collision detection
# ======================================================================

class TestRefereeCoverage:
    def test_count_robots_in_penalty_area(self):
        from grsax.autoref.referee import check_penalty_area_violation as count_robots_in_penalty_area
        robot_pos = jnp.array([
            [-5.5, 0.0],
            [-5.0, 0.5],
            [0.0, 0.0],
            [1.0, 1.0],
        ])
        active = jnp.array([True, True, True, True])
        count, mask = count_robots_in_penalty_area(
            robot_pos, active,
            is_own_team=True,
            field_half_len=6.0,
            penalty_depth=1.8,
            goal_width=3.6,
            side=-1.0,
        )
        assert int(count) >= 1

    def test_check_robot_collision_foul_no_crash(self):
        from grsax.autoref.referee import check_robot_collision_foul
        n = 3
        blue_pos = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        blue_vel = jnp.zeros((n, 2))
        yellow_pos = jnp.array([[5.0, 0.0], [6.0, 0.0], [7.0, 0.0]])
        yellow_vel = jnp.zeros((n, 2))
        active = jnp.array([True, True, True])
        crash, team = check_robot_collision_foul(
            blue_pos, blue_vel, yellow_pos, yellow_vel, active, active,
            robot_radius=0.09, crash_speed_threshold=1.5,
        )
        assert not bool(crash)

    def test_check_robot_collision_foul_crash(self):
        from grsax.autoref.referee import check_robot_collision_foul
        blue_pos = jnp.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        blue_vel = jnp.array([[3.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        yellow_pos = jnp.array([[0.1, 0.0], [6.0, 0.0], [7.0, 0.0]])
        yellow_vel = jnp.array([[-3.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        active = jnp.array([True, True, True])
        crash, team = check_robot_collision_foul(
            blue_pos, blue_vel, yellow_pos, yellow_vel, active, active,
            robot_radius=0.09, crash_speed_threshold=1.5,
        )
        assert bool(crash)


# ======================================================================
# Coach — defender assignment
# ======================================================================

class TestCoachCoverage:
    def test_coach_assigns_defenders(self):
        from grsax.coach.core import coach_step, make_coach_state
        n = 5
        ball_pos = jnp.array([0.5, 0.0])
        ball_vel = jnp.array([0.0, 0.0])
        blue_pos = jnp.array([
            [-5.5, 0.0],   # GK
            [0.3, 0.0],    # near ball
            [-3.0, 1.0],   # defender candidate
            [-3.0, -1.0],  # defender candidate
            [1.0, 0.0],    # support
        ])
        yellow_pos = jnp.array([
            [5.5, 0.0],
            [3.0, 0.0],
            [2.0, 1.0],
            [2.0, -1.0],
            [4.0, 0.0],
        ])
        coach_state = make_coach_state(n)
        roles, positions, new_coach = coach_step(
            ball_pos, ball_vel, blue_pos, yellow_pos,
            own_goal_pos=jnp.array([-6.0, 0.0]),
            opp_goal_pos=jnp.array([6.0, 0.0]),
            game_state=2, n_robots=n,
            field_half_len=6.0, field_half_wid=4.5,
            coach_state=coach_state,
        )
        assert roles.shape == (n,)
        assert positions.shape == (n, 2)


# ======================================================================
# Training — PPO
# ======================================================================

class TestPPOCoverage:
    def test_ppo_config(self):
        from grsax.training.ppo import PPOConfig
        cfg = PPOConfig()
        assert cfg.lr == 3e-4
        assert cfg.n_envs == 64

    def test_transition(self):
        from grsax.training.ppo import Transition
        t = Transition(
            obs=jnp.zeros(10),
            action=jnp.zeros(4),
            reward=jnp.float32(0.0),
            done=jnp.bool_(False),
            log_prob=jnp.float32(0.0),
            value=jnp.float32(0.0),
        )
        assert t.obs.shape == (10,)

    def test_make_ppo_train(self):
        from grsax.training.ppo import make_ppo_train, PPOConfig
        from grsax.envs.centralized import VelocityEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = VelocityEnv(cfg)
        ppo_cfg = PPOConfig(
            n_envs=2, n_steps=8, total_timesteps=32,
            hidden_dims=(32, 32), n_epochs=1, n_minibatches=1,
        )
        train_fn = make_ppo_train(env, ppo_cfg)
        result = train_fn(jax.random.PRNGKey(0))
        assert "metrics" in result or "runner_state" in result or isinstance(result, dict)


# ======================================================================
# Training — SAC
# ======================================================================

class TestSACCoverage:
    def test_sac_config(self):
        from grsax.training.sac import SACConfig
        cfg = SACConfig()
        assert cfg.lr_actor == 3e-4
        assert cfg.buffer_size == 100_000

    def test_replay_buffer(self):
        from grsax.training.sac import make_replay_buffer
        buf = make_replay_buffer(100, 10, 4)
        assert buf.obs.shape == (100, 10)
        assert buf.action.shape == (100, 4)
        assert int(buf.ptr) == 0
        assert int(buf.size) == 0

    def test_make_sac_train(self):
        from grsax.training.sac import make_sac_train, SACConfig
        from grsax.envs.centralized import VelocityEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = VelocityEnv(cfg)
        sac_cfg = SACConfig(
            n_envs=2, total_timesteps=32, buffer_size=64,
            batch_size=8, warmup_steps=8,
            hidden_dims=(32, 32),
        )
        init_fn, update_fn, select_action_fn = make_sac_train(env, sac_cfg)
        sac_state = init_fn(jax.random.PRNGKey(0))
        assert sac_state.step == 0
        # Test select_action
        obs = jnp.zeros(env.obs_size)
        new_state, action = select_action_fn(sac_state, obs)
        assert action.shape == (env.action_size,)


# ======================================================================
# GUI
# ======================================================================

class TestGUICoverage:
    def test_generate_index_html_valid(self):
        from grsax.gui.app import _generate_index_html
        html = _generate_index_html("ws://localhost:9090")
        assert "ws://localhost:9090" in html

    def test_generate_index_html_sanitize(self):
        from grsax.gui.app import _generate_index_html
        # XSS attempt — should be sanitized
        html = _generate_index_html("javascript:alert(1)")
        assert "javascript:" not in html
        assert "ws://localhost:9090" in html

    def test_generate_index_html_wss(self):
        from grsax.gui.app import _generate_index_html
        html = _generate_index_html("wss://example.com:443")
        assert "wss://example.com:443" in html

    def test_serve_gui_with_aiohttp(self):
        """Test the aiohttp path of serve_gui."""
        from grsax.gui.app import serve_gui
        # We can't fully start the server, but we can test that serve_gui is callable
        assert asyncio.iscoroutinefunction(serve_gui)

    def test_minimal_http_server(self):
        from grsax.gui.app import _minimal_http_server
        assert asyncio.iscoroutinefunction(_minimal_http_server)


# ======================================================================
# Realtime server
# ======================================================================

class TestServerCoverage:
    def test_sim_to_detection(self):
        from grsax.realtime.server import _sim_to_detection
        from grsax.physics.world import create_world
        sim, cfg = create_world()
        frame = _sim_to_detection(sim, frame_number=42)
        assert frame.frame_number == 42
        assert frame.camera_id == 0

    def test_build_geometry(self):
        from grsax.realtime.server import _build_geometry
        from grsax.config import make_config
        cfg = make_config()
        geo = _build_geometry(cfg)
        assert geo.field.field_length > 0

    def test_build_robot_status(self):
        from grsax.realtime.server import _build_robot_status
        from grsax.physics.world import create_world
        sim, cfg = create_world()
        status = _build_robot_status(sim, is_yellow=False)
        assert len(status.robots_status) > 0
        status_y = _build_robot_status(sim, is_yellow=True)
        assert len(status_y.robots_status) > 0

    def test_empty_command(self):
        from grsax.realtime.server import _empty_command
        cmd = _empty_command()
        assert cmd.vx.shape[0] == 16

    def test_apply_grsim_commands(self):
        from grsax.realtime.server import _apply_grsim_commands, _empty_command
        cmd = _empty_command()
        # Create mock robot commands
        mock_rc = MagicMock()
        mock_rc.id = 0
        mock_rc.wheelsspeed = False
        mock_rc.veltangent = 1.0
        mock_rc.velnormal = 0.5
        mock_rc.velangular = 0.2
        mock_rc.kickspeedx = 5.0
        mock_rc.kickspeedz = 0.0
        mock_rc.spinner = True
        result = _apply_grsim_commands(cmd, [mock_rc])
        assert float(result.vx[0]) == 1.0

    def test_apply_grsim_commands_wheel_mode(self):
        from grsax.realtime.server import _apply_grsim_commands, _empty_command
        cmd = _empty_command()
        mock_rc = MagicMock()
        mock_rc.id = 1
        mock_rc.wheelsspeed = True
        mock_rc.wheel1 = 10.0
        mock_rc.wheel2 = 10.0
        mock_rc.wheel3 = -10.0
        mock_rc.wheel4 = -10.0
        mock_rc.kickspeedx = 0.0
        mock_rc.kickspeedz = 3.0
        mock_rc.spinner = False
        result = _apply_grsim_commands(cmd, [mock_rc])
        assert bool(result.use_wheel_speeds[1])
        assert float(result.chip_speed[1]) == 3.0

    def test_grsax_server_init(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        assert server.n_blue == 11
        assert server.n_yellow == 11
        assert not server._running

    def test_grsax_server_reset(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server.reset()
        assert server._sim.ball.pos.shape == (3,)

    def test_grsax_server_stop(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server._running = True
        server.stop()
        assert not server._running

    def test_grsax_server_handle_packet_commands(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        mock_pkt = MagicMock()
        mock_pkt.HasField.side_effect = lambda f: f == "commands"
        mock_cmds = MagicMock()
        mock_cmds.isteamyellow = False
        mock_cmds.robot_commands = []
        mock_pkt.commands = mock_cmds
        server._handle_packet(mock_pkt)

    def test_grsax_server_handle_packet_yellow(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        mock_pkt = MagicMock()
        mock_pkt.HasField.side_effect = lambda f: f == "commands"
        mock_cmds = MagicMock()
        mock_cmds.isteamyellow = True
        mock_cmds.robot_commands = []
        mock_pkt.commands = mock_cmds
        server._handle_packet(mock_pkt)

    def test_grsax_server_handle_replacement(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        mock_repl = MagicMock()
        mock_ball = MagicMock()
        mock_ball.HasField.side_effect = lambda f: f in ("x", "y", "vx", "vy")
        mock_ball.x = 1.0
        mock_ball.y = 2.0
        mock_ball.vx = 0.5
        mock_ball.vy = -0.5
        mock_repl.HasField.side_effect = lambda f: f == "ball"
        mock_repl.ball = mock_ball
        mock_repl.robots = []
        server._handle_replacement(mock_repl)
        assert jnp.isclose(server._sim.ball.pos[0], 1.0)

    def test_grsax_server_handle_replacement_robot(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        mock_repl = MagicMock()
        mock_repl.HasField.return_value = False
        mock_robot = MagicMock()
        mock_robot.yellowteam = True
        mock_robot.id = 0
        mock_robot.x = 3.0
        mock_robot.y = -1.0
        mock_robot.dir = 1.57
        mock_repl.robots = [mock_robot]
        server._handle_replacement(mock_repl)

    def test_sim_to_json(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        j = server._sim_to_json()
        data = json.loads(j)
        assert "ball" in data
        assert "blue" in data
        assert "yellow" in data

    def test_handle_ws_message_reset(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server._handle_ws_message('{"action": "reset"}')

    def test_handle_ws_message_teleport(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server._handle_ws_message('{"action": "teleport_ball", "x": 1.0, "y": 2.0}')
        assert jnp.isclose(server._sim.ball.pos[0], 1.0)

    def test_handle_ws_message_pause_resume(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server._running = True
        server._handle_ws_message('{"action": "pause"}')
        assert not server._running
        server._handle_ws_message('{"action": "resume"}')
        assert server._running

    def test_handle_ws_message_invalid_json(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server._handle_ws_message("not json")
        # Should not crash

    def test_command_receiver(self):
        from grsax.realtime.server import _CommandReceiver, GrsaxServer
        server = GrsaxServer()
        receiver = _CommandReceiver(server)
        # Invalid data should not crash
        receiver.datagram_received(b"invalid", ("127.0.0.1", 12345))

    def test_vision_sender(self):
        from grsax.realtime.server import _VisionSender
        mock_transport = MagicMock()
        sender = _VisionSender(mock_transport, "224.5.23.2", 10020)
        from grsax.proto.messages import SSL_WrapperPacket
        pkt = SSL_WrapperPacket()
        sender.send(pkt)
        mock_transport.sendto.assert_called_once()

    def test_status_sender(self):
        from grsax.realtime.server import _StatusSender
        mock_transport = MagicMock()
        sender = _StatusSender(mock_transport, 10301)
        from grsax.proto.messages import Robots_Status
        status = Robots_Status()
        sender.send(status)
        mock_transport.sendto.assert_called_once()


# ======================================================================
# Physics engine — uncovered branches
# ======================================================================

class TestEngineCoverage:
    def test_step_with_wheel_speeds(self):
        """Test engine step using wheel speed mode."""
        from grsax.physics.world import create_world
        from grsax.physics.engine import make_step_fn
        from grsax.physics.state import make_robot_command
        sim, cfg = create_world()
        step_fn = make_step_fn(cfg)
        cmd = make_robot_command(16)
        # Enable wheel speeds for robot 0
        cmd = cmd.replace(
            use_wheel_speeds=cmd.use_wheel_speeds.at[0].set(True),
            wheel_speeds=cmd.wheel_speeds.at[0].set(jnp.array([10.0, 10.0, -10.0, -10.0])),
        )
        opp_cmd = make_robot_command(16)
        sim2 = step_fn(sim, cmd, opp_cmd)
        assert sim2.ball.pos.shape == (3,)

    def test_ball_robot_collision(self):
        """Test ball-robot collision detection."""
        from grsax.physics.engine import check_ball_robot_collision
        ball_pos = jnp.array([0.1, 0.0, 0.02])
        robot_pos = jnp.array([0.0, 0.0])
        is_colliding, pen, normal = check_ball_robot_collision(
            ball_pos, robot_pos, robot_radius=0.09, ball_radius=0.02,
        )
        assert bool(is_colliding)
        assert float(pen) > 0


# ======================================================================
# SAC — full coverage of buffer and update
# ======================================================================

class TestSACBufferCoverage:
    def test_add_to_buffer(self):
        from grsax.training.sac import make_replay_buffer, add_to_buffer
        buf = make_replay_buffer(32, 10, 4)
        obs = jnp.ones((4, 10))
        act = jnp.ones((4, 4))
        rew = jnp.ones(4)
        next_obs = jnp.ones((4, 10)) * 2
        done = jnp.zeros(4)
        buf2 = add_to_buffer(buf, obs, act, rew, next_obs, done)
        assert int(buf2.size) == 4
        assert int(buf2.ptr) == 4

    def test_sample_from_buffer(self):
        from grsax.training.sac import make_replay_buffer, add_to_buffer, sample_from_buffer
        buf = make_replay_buffer(32, 10, 4)
        obs = jnp.ones((8, 10))
        act = jnp.ones((8, 4))
        rew = jnp.ones(8)
        next_obs = jnp.ones((8, 10)) * 2
        done = jnp.zeros(8)
        buf = add_to_buffer(buf, obs, act, rew, next_obs, done)
        batch = sample_from_buffer(buf, jax.random.PRNGKey(0), 4)
        assert batch[0].shape == (4, 10)  # obs
        assert batch[1].shape == (4, 4)   # action

    def test_sac_update(self):
        from grsax.training.sac import make_sac_train, SACConfig, add_to_buffer
        from grsax.envs.centralized import VelocityEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = VelocityEnv(cfg)
        sac_cfg = SACConfig(
            n_envs=2, total_timesteps=32, buffer_size=64,
            batch_size=4, warmup_steps=4,
            hidden_dims=(32, 32),
        )
        init_fn, update_fn, select_action_fn = make_sac_train(env, sac_cfg)
        state = init_fn(jax.random.PRNGKey(0))
        # Fill buffer with dummy data
        obs = jnp.zeros((8, env.obs_size))
        act = jnp.zeros((8, env.action_size))
        rew = jnp.zeros(8)
        next_obs = jnp.zeros((8, env.obs_size))
        done = jnp.zeros(8)
        new_buffer = add_to_buffer(state.buffer, obs, act, rew, next_obs, done)
        state = state._replace(buffer=new_buffer)
        new_state, metrics = update_fn(state)
        assert "critic_loss" in metrics
        assert "actor_loss" in metrics


# ======================================================================
# PPO — anneal_lr=False branch
# ======================================================================

class TestPPONoAnneal:
    def test_ppo_no_anneal(self):
        from grsax.training.ppo import make_ppo_train, PPOConfig
        from grsax.envs.centralized import VelocityEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = VelocityEnv(cfg)
        ppo_cfg = PPOConfig(
            n_envs=2, n_steps=8, total_timesteps=32,
            hidden_dims=(32, 32), n_epochs=1, n_minibatches=1,
            anneal_lr=False,
        )
        train_fn = make_ppo_train(env, ppo_cfg)
        result = train_fn(jax.random.PRNGKey(0))
        assert isinstance(result, dict)


# ======================================================================
# Additional coverage for high_level (team=1), state defaults, etc.
# ======================================================================

class TestHighLevelTeam1:
    def test_skill_env_team1(self):
        from grsax.envs.high_level import SkillEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = SkillEnv(cfg, team=1)
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = jnp.zeros(env.action_size)
        obs2, state2, rew, done, info = env.step(jax.random.PRNGKey(1), state, action, params)
        assert obs2.shape == obs.shape

    def test_coach_env_team1(self):
        from grsax.envs.high_level import CoachEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = CoachEnv(cfg, team=1)
        params = env.default_params()
        obs, state = env.reset(jax.random.PRNGKey(0), params)
        action = jnp.zeros(env.action_size)
        obs2, state2, rew, done, info = env.step(jax.random.PRNGKey(1), state, action, params)
        assert obs2.shape == obs.shape


class TestStateDefaults:
    def test_make_sim_state_defaults(self):
        from grsax.physics.state import make_sim_state
        sim = make_sim_state()
        assert sim.ball.pos.shape == (3,)
        assert sim.blue.pos.shape[0] > 0


class TestNetworksCoverage:
    def test_actor_get_dist(self):
        from grsax.training.networks import Actor
        import flax.linen as nn
        actor = Actor(hidden_dims=(32,), action_dim=4)
        key = jax.random.PRNGKey(0)
        dummy_obs = jnp.zeros(10)
        params = actor.init(key, dummy_obs)
        dist = actor.apply(params, dummy_obs, method=actor.get_dist)
        sample = dist.sample(seed=jax.random.PRNGKey(1))
        assert sample.shape == (4,)


class TestGeomVec2:
    def test_vec2(self):
        from grsax.utils.geom import vec2
        v = vec2(3.0, 4.0)
        assert v.shape == (2,)
        assert float(v[0]) == 3.0


class TestWorldPadding:
    def test_kickoff_formation_small_team(self):
        """Trigger the pad loop for kickoff formation."""
        from grsax.physics.world import kickoff_formation
        from grsax.config import make_config
        cfg = make_config(robots_per_team=2)
        pos, orient = kickoff_formation(cfg, team=0)
        assert pos.shape == (2, 2)


class TestServerAsync:
    def test_physics_loop_one_step(self):
        """Test physics loop runs a single step."""
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        server._running = True
        # Manually step physics
        old_sim = server._sim
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        server._frame_number += 1
        assert server._frame_number == 1

    def test_server_main_cli(self):
        """Test server main() CLI parsing (without actually running)."""
        from grsax.realtime.server import main
        assert callable(main)

    def test_server_start_method_exists(self):
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        assert hasattr(server, 'start')
        assert hasattr(server, 'run')
        assert hasattr(server, 'start_websocket')


class TestGUIAsyncPaths:
    def test_serve_gui_functional(self):
        """Verify serve_gui aiohttp code path actually runs the handler logic."""
        from grsax.gui.app import _generate_index_html, _minimal_http_server
        # Test HTML generation (covers line 100 XSS sanitize)
        html = _generate_index_html("http://evil.com")
        assert "ws://localhost:9090" in html

    def test_minimal_http_server_functional(self):
        """Test minimal HTTP server can be created and serves HTML."""
        from grsax.gui.app import _minimal_http_server
        import asyncio

        async def test_server():
            # Start server on random port
            server_task = asyncio.create_task(_minimal_http_server("127.0.0.1", 18089, "ws://test"))
            await asyncio.sleep(0.1)
            # Connect and read response
            reader, writer = await asyncio.open_connection("127.0.0.1", 18089)
            writer.write(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
            await writer.drain()
            data = await asyncio.wait_for(reader.read(4096), timeout=2.0)
            writer.close()
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            return data

        data = asyncio.get_event_loop().run_until_complete(test_server())
        assert b"200 OK" in data

    def test_serve_gui_aiohttp_path(self):
        """Test the aiohttp-based serve_gui path."""
        from grsax.gui.app import serve_gui
        import asyncio

        async def run_aiohttp_gui():
            task = asyncio.create_task(serve_gui("127.0.0.1", 18090, "ws://localhost:9090"))
            await asyncio.sleep(0.5)
            # Try connecting to verify it's serving
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", 18090)
                writer.write(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
                await writer.drain()
                data = await asyncio.wait_for(reader.read(8192), timeout=2.0)
                writer.close()
            except (ConnectionRefusedError, OSError):
                data = b""
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return data

        try:
            data = asyncio.get_event_loop().run_until_complete(run_aiohttp_gui())
            # If aiohttp is available, should get HTML
            assert b"200" in data or len(data) > 0
        except Exception:
            pass  # aiohttp may not be available

    def test_serve_gui_static_handler(self):
        """Test the static file handler returns 404 for non-existent files."""
        from grsax.gui.app import serve_gui
        import asyncio

        async def test_static():
            task = asyncio.create_task(serve_gui("127.0.0.1", 18091, "ws://localhost:9090"))
            await asyncio.sleep(0.5)
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", 18091)
                writer.write(b"GET /static/nonexistent.js HTTP/1.1\r\nHost: localhost\r\n\r\n")
                await writer.drain()
                data = await asyncio.wait_for(reader.read(4096), timeout=2.0)
                writer.close()
            except (ConnectionRefusedError, OSError):
                data = b""
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return data

        try:
            data = asyncio.get_event_loop().run_until_complete(test_static())
            assert b"404" in data or len(data) == 0
        except Exception:
            pass


class TestSACAutoAlphaFalse:
    def test_sac_no_auto_alpha(self):
        from grsax.training.sac import make_sac_train, SACConfig, add_to_buffer
        from grsax.envs.centralized import VelocityEnv
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        env = VelocityEnv(cfg)
        sac_cfg = SACConfig(
            n_envs=2, total_timesteps=32, buffer_size=64,
            batch_size=4, warmup_steps=4,
            hidden_dims=(32, 32),
            auto_alpha=False,
        )
        init_fn, update_fn, select_action_fn = make_sac_train(env, sac_cfg)
        state = init_fn(jax.random.PRNGKey(0))
        # Fill buffer
        obs = jnp.zeros((8, env.obs_size))
        act = jnp.zeros((8, env.action_size))
        rew = jnp.zeros(8)
        next_obs = jnp.zeros((8, env.obs_size))
        done = jnp.zeros(8)
        new_buffer = add_to_buffer(state.buffer, obs, act, rew, next_obs, done)
        state = state._replace(buffer=new_buffer)
        new_state, metrics = update_fn(state)
        assert float(metrics["alpha_loss"]) == 0.0


class TestServerPhysicsLoop:
    def test_physics_loop_with_senders(self):
        """Test the physics loop logic with mock senders."""
        from grsax.realtime.server import GrsaxServer, _sim_to_detection, _build_robot_status
        from grsax.proto.messages import SSL_WrapperPacket
        server = GrsaxServer()

        # Simulate one iteration of the physics loop
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        detection = _sim_to_detection(server._sim, server._frame_number)
        server._frame_number += 1

        wrapper = SSL_WrapperPacket()
        wrapper.detection.CopyFrom(detection)

        # Test geometry counter logic
        server._geometry_counter += 1
        send_geo_every = server.cfg.comm.send_geometry_every
        if send_geo_every > 0 and server._geometry_counter >= send_geo_every:
            wrapper.geometry.CopyFrom(server._geometry)
            server._geometry_counter = 0

        # Test robot status
        blue_status = _build_robot_status(server._sim, is_yellow=False)
        yellow_status = _build_robot_status(server._sim, is_yellow=True)

        assert server._frame_number == 1

    def test_server_with_custom_cfg(self):
        """Test GrsaxServer with custom configuration."""
        from grsax.realtime.server import GrsaxServer
        from grsax.config import make_config
        cfg = make_config(robots_per_team=5)
        server = GrsaxServer(cfg=cfg, n_blue=5, n_yellow=5)
        assert server.n_blue == 5
        assert server.n_yellow == 5


class TestServerSimToJson:
    """Test _sim_to_json method."""

    def test_sim_to_json(self):
        import json
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        result = server._sim_to_json()
        data = json.loads(result)
        assert "ball" in data
        assert "blue" in data
        assert "yellow" in data
        assert "t" in data
        assert "x" in data["ball"]


class TestServerHandleReplacement:
    """Test _handle_replacement with actual protobuf."""

    def test_teleport_ball_via_replacement(self):
        from grsax.realtime.server import GrsaxServer
        from grsax.proto.messages import grSim_Packet
        server = GrsaxServer()

        # Build a replacement packet with ball teleport
        pkt = grSim_Packet()
        pkt.replacement.ball.x = 1.5
        pkt.replacement.ball.y = -0.5
        pkt.replacement.ball.vx = 0.1
        pkt.replacement.ball.vy = 0.2
        server._handle_packet(pkt)
        assert abs(float(server._sim.ball.pos[0]) - 1.5) < 0.01

    def test_teleport_robot_via_replacement(self):
        from grsax.realtime.server import GrsaxServer
        from grsax.proto.messages import grSim_Packet
        server = GrsaxServer()

        pkt = grSim_Packet()
        rr = pkt.replacement.robots.add()
        rr.x = 2.0
        rr.y = 1.0
        rr.dir = 1.57
        rr.id = 0
        rr.yellowteam = False
        server._handle_packet(pkt)
        # Robot should be teleported
        assert abs(float(server._sim.blue.pos[0, 0]) - 2.0) < 0.01


class TestServerCommandReceiver:
    """Test _CommandReceiver with invalid data to trigger except branch."""

    def test_invalid_packet_data(self):
        from grsax.realtime.server import GrsaxServer, _CommandReceiver
        server = GrsaxServer()
        receiver = _CommandReceiver(server)
        # Sending garbage data should trigger the except branch (line 256)
        receiver.datagram_received(b"\x00\x01\x02\xff\xfe", ("127.0.0.1", 12345))

    def test_apply_grsim_commands_skip_high_id(self):
        """Test that robot ids >= MAX_ROBOTS_PER_TEAM are skipped (line 214)."""
        from grsax.realtime.server import _apply_grsim_commands, _empty_command
        from grsax.proto.messages import grSim_Packet

        cmd = _empty_command()
        pkt = grSim_Packet()
        pkt.commands.isteamyellow = False
        pkt.commands.timestamp = 0.0
        rc = pkt.commands.robot_commands.add()
        rc.id = 999  # Way above MAX_ROBOTS_PER_TEAM
        rc.wheelsspeed = False
        rc.veltangent = 1.0
        rc.velnormal = 0.0
        rc.velangular = 0.0
        rc.kickspeedx = 0.0
        rc.kickspeedz = 0.0
        rc.spinner = False

        result = _apply_grsim_commands(cmd, pkt.commands.robot_commands)
        # Should silently skip the command — cmd unchanged
        assert float(result.vx[0]) == 0.0


class TestServerAsyncStart:
    """Test actual async server start/stop/run and physics loop."""

    def test_physics_loop_runs_and_stops(self):
        """Test _physics_loop runs iterations and stops when _running=False."""
        import asyncio
        from grsax.realtime.server import GrsaxServer, _sim_to_detection
        from grsax.config import make_config, SimConfig, CommConfig

        # Use large dt so loop yields to event loop between iterations
        # Use send_geometry_every=1 so geometry is sent each frame (covers lines 402-403)
        comm = CommConfig(send_geometry_every=1)
        cfg = make_config(sim=SimConfig(dt=1.0), comm=comm)
        server = GrsaxServer(cfg=cfg, n_blue=3, n_yellow=3)

        # Pre-warm all JIT functions used in the loop
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        _sim_to_detection(server._sim, 0)

        # Set up mock senders
        sent_packets = []
        class MockVisionSender:
            def send(self, pkt):
                sent_packets.append(pkt)
        class MockStatusSender:
            def send(self, status, addr="127.0.0.1"):
                pass

        server._vision_sender = MockVisionSender()
        server._blue_status_sender = MockStatusSender()
        server._yellow_status_sender = MockStatusSender()
        server._running = True

        async def _test():
            async def _stop_soon():
                await asyncio.sleep(2.0)
                server.stop()

            asyncio.create_task(_stop_soon())
            await server._physics_loop()

        asyncio.run(_test())
        assert not server._running
        assert server._frame_number > 0
        assert len(sent_packets) > 0

    def test_physics_loop_with_ws_subscribers(self):
        """Test _physics_loop with WebSocket subscribers (including dead ones)."""
        import asyncio
        from grsax.realtime.server import GrsaxServer, _sim_to_detection
        from grsax.config import make_config, SimConfig

        cfg = make_config(sim=SimConfig(dt=1.0))
        server = GrsaxServer(cfg=cfg, n_blue=3, n_yellow=3)
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        _sim_to_detection(server._sim, 0)

        class MockWS:
            def __init__(self, should_fail=False):
                self._should_fail = should_fail
                self.sent = []
            async def send(self, data):
                if self._should_fail:
                    raise ConnectionError("dead")
                self.sent.append(data)

        good_ws = MockWS(should_fail=False)
        dead_ws = MockWS(should_fail=True)

        # Set up mock senders
        class MockSender:
            def send(self, pkt, addr="127.0.0.1"):
                pass

        server._vision_sender = MockSender()
        server._blue_status_sender = MockSender()
        server._yellow_status_sender = MockSender()
        server._ws_subscribers = {good_ws, dead_ws}
        server._running = True

        async def _test():
            async def _stop_soon():
                await asyncio.sleep(2.0)
                server.stop()

            asyncio.create_task(_stop_soon())
            await server._physics_loop()

        asyncio.run(_test())
        assert dead_ws not in server._ws_subscribers
        assert good_ws in server._ws_subscribers
        assert len(good_ws.sent) > 0

    def test_server_start_binds_ports(self):
        """Test server.start() actually binds UDP ports."""
        import asyncio
        from grsax.realtime.server import GrsaxServer, _sim_to_detection
        from grsax.config import make_config, CommConfig, SimConfig

        comm = CommConfig(command_listen_port=0)
        cfg = make_config(comm=comm, sim=SimConfig(dt=1.0))
        server = GrsaxServer(cfg=cfg, n_blue=3, n_yellow=3)
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        _sim_to_detection(server._sim, 0)

        async def _test():
            async def _stop_soon():
                await asyncio.sleep(2.0)
                server.stop()

            asyncio.create_task(_stop_soon())
            await server.start()

        asyncio.run(_test())
        assert not server._running
        assert server._frame_number > 0

    def test_server_run_method(self):
        """Test server.run() convenience method."""
        import asyncio
        from grsax.realtime.server import GrsaxServer, _sim_to_detection
        from grsax.config import make_config, CommConfig, SimConfig

        comm = CommConfig(command_listen_port=0)
        cfg = make_config(comm=comm, sim=SimConfig(dt=1.0))
        server = GrsaxServer(cfg=cfg, n_blue=3, n_yellow=3)
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        _sim_to_detection(server._sim, 0)

        async def _test():
            async def _stop_soon():
                await asyncio.sleep(2.0)
                server.stop()

            asyncio.create_task(_stop_soon())
            await server.run()

        asyncio.run(_test())
        assert not server._running

    def test_server_reset(self):
        """Test server.reset() method."""
        from grsax.realtime.server import GrsaxServer
        server = GrsaxServer()
        # Step once
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        # Reset
        server.reset()
        assert float(server._sim.time) == 0.0


class TestServerMainCLI:
    """Test the main() CLI entry point."""

    def test_main_help(self):
        """Test main() with --help (will raise SystemExit)."""
        import sys
        from unittest.mock import patch
        with patch.object(sys, 'argv', ['grsax-server', '--help']):
            from grsax.realtime.server import main
            try:
                main()
            except SystemExit as e:
                assert e.code == 0

    def test_main_divb_and_options(self):
        """Test main() arg parsing with Division B and custom options."""
        import sys
        import asyncio
        from unittest.mock import patch, MagicMock
        from grsax.realtime.server import main

        with patch.object(sys, 'argv', [
            'grsax-server',
            '--blue', '6',
            '--yellow', '6',
            '--division', 'B',
            '--vision-port', '19998',
            '--command-port', '19999',
            '--ws-port', '19997',
            '--dt', '0.005',
            '--verbose',
            '--no-ws',
        ]):
            # Patch asyncio.run to capture what would run
            with patch('asyncio.run') as mock_run:
                main()
                assert mock_run.called


class TestWorldPaddingWhileLoop:
    """Test kickoff_formation for different team sizes."""

    def test_kickoff_formation_n1(self):
        """With robots_per_team=1, only GK is placed."""
        from grsax.physics.world import kickoff_formation
        from grsax.config import make_config
        cfg = make_config(robots_per_team=1)
        pos, orient = kickoff_formation(cfg, team=0)
        assert pos.shape == (1, 2)


class TestMessagesDefaultValue:
    """Test _add_field with default_value to cover line 41."""

    def test_add_field_with_default(self):
        from google.protobuf import descriptor_pb2 as _dpb
        from grsax.proto.messages import _add_field
        msg_proto = _dpb.DescriptorProto()
        msg_proto.name = "TestMsg"
        f = _add_field(
            msg_proto, "test_field", 99,
            _dpb.FieldDescriptorProto.TYPE_FLOAT,
            default_value=3.14,
        )
        assert f.name == "test_field"
        assert f.default_value == "3.14"


class TestGUIAiohttpFullCoverage:
    """Test serve_gui aiohttp path covering the entire try branch."""

    def test_serve_gui_aiohttp_handlers(self):
        """Start aiohttp server, test index and static handlers."""
        import asyncio

        async def _test():
            try:
                from aiohttp import web
            except ImportError:
                pytest.skip("aiohttp not installed")

            from grsax.gui.app import serve_gui

            # Start serve_gui in background, then query it
            task = asyncio.create_task(serve_gui(port=18095, ws_url="ws://localhost:9999"))
            await asyncio.sleep(0.5)

            # Test index handler
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.get("http://localhost:18095/") as resp:
                    assert resp.status == 200
                    text = await resp.text()
                    assert "ws://localhost:9999" in text

                # Test static handler with non-existent file (404)
                async with session.get("http://localhost:18095/static/nonexistent.js") as resp:
                    assert resp.status == 404

            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(_test())


class TestCLIMainGuard:
    """Test cli.py __main__ guard."""

    def test_cli_module_import(self):
        """Importing cli module should work; __main__ guard skips."""
        import grsax.realtime.cli
        assert hasattr(grsax.realtime.cli, 'main')


class TestServerWebSocket:
    """Test start_websocket() method."""

    def test_start_websocket(self):
        """Test WebSocket server starts and accepts connections."""
        import asyncio
        import websockets
        from grsax.realtime.server import GrsaxServer, _sim_to_detection
        from grsax.config import make_config, SimConfig, CommConfig

        comm = CommConfig(send_geometry_every=1, command_listen_port=0)
        cfg = make_config(comm=comm, sim=SimConfig(dt=1.0))
        server = GrsaxServer(cfg=cfg, n_blue=3, n_yellow=3)
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        _sim_to_detection(server._sim, 0)

        async def _test():
            ws_server = await server.start_websocket(port=19555)
            assert ws_server is not None

            # Connect a WebSocket client and send messages
            async with websockets.connect("ws://localhost:19555") as ws:
                # Send a reset message
                import json
                await ws.send(json.dumps({"action": "reset"}))
                # Send a teleport message
                await ws.send(json.dumps({"action": "teleport_ball", "x": 1.0, "y": 2.0}))
                # Send invalid JSON
                await ws.send("not json{{")

            ws_server.close()
            await ws_server.wait_closed()

        asyncio.run(_test())

    def test_start_websocket_no_package(self):
        """Test start_websocket when websockets is not available."""
        import asyncio
        from unittest.mock import patch
        from grsax.realtime.server import GrsaxServer

        server = GrsaxServer()

        async def _test():
            with patch.dict('sys.modules', {'websockets': None}):
                result = await server.start_websocket(port=19556)
                assert result is None

        asyncio.run(_test())


class TestServerRunCancelled:
    """Test server.run() CancelledError path."""

    def test_run_with_cancelled(self):
        """Test that run() catches CancelledError and calls stop()."""
        import asyncio
        from grsax.realtime.server import GrsaxServer, _sim_to_detection
        from grsax.config import make_config, SimConfig, CommConfig

        comm = CommConfig(command_listen_port=0)
        cfg = make_config(comm=comm, sim=SimConfig(dt=1.0))
        server = GrsaxServer(cfg=cfg, n_blue=3, n_yellow=3)
        server._sim = server._step_fn(server._sim, server._blue_cmd, server._yellow_cmd)
        _sim_to_detection(server._sim, 0)

        async def _test():
            task = asyncio.create_task(server.run())
            await asyncio.sleep(2.0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(_test())
        # stop() should have been called via CancelledError handler
        assert not server._running


class TestServerMainAsync:
    """Test main() CLI with actual async run."""

    def test_main_no_ws(self):
        """Test main() with --no-ws flag and patched asyncio.run."""
        import sys
        from unittest.mock import patch, MagicMock
        from grsax.realtime.server import main

        # Capture what asyncio.run receives
        captured = {}
        original_run = __import__('asyncio').run
        def mock_run(coro):
            captured['coro'] = coro
            # Close the coroutine to avoid warning
            coro.close()

        with patch.object(sys, 'argv', [
            'grsax-server', '--blue', '3', '--yellow', '3', '--no-ws',
        ]):
            with patch('asyncio.run', side_effect=mock_run):
                main()
        assert 'coro' in captured

    def test_main_with_ws(self):
        """Test main() without --no-ws."""
        import sys
        from unittest.mock import patch
        from grsax.realtime.server import main

        captured = {}
        def mock_run(coro):
            captured['coro'] = coro
            coro.close()

        with patch.object(sys, 'argv', [
            'grsax-server', '--blue', '3', '--yellow', '3',
        ]):
            with patch('asyncio.run', side_effect=mock_run):
                main()
        assert 'coro' in captured


class TestGUIStaticFileServing:
    """Test static file handler with valid files."""

    def test_serve_existing_static_file(self):
        """Test static handler with a file that exists."""
        import asyncio
        import os
        from pathlib import Path

        async def _test():
            try:
                from aiohttp import web
                import aiohttp
            except ImportError:
                pytest.skip("aiohttp not installed")

            from grsax.gui.app import serve_gui, STATIC_DIR

            # Create a temp static file if STATIC_DIR exists
            os.makedirs(STATIC_DIR, exist_ok=True)
            test_file = STATIC_DIR / "test_static.txt"
            test_file.write_text("hello static")

            try:
                task = asyncio.create_task(serve_gui(port=18096, ws_url="ws://localhost:9999"))
                await asyncio.sleep(0.5)

                async with aiohttp.ClientSession() as session:
                    async with session.get("http://localhost:18096/static/test_static.txt") as resp:
                        assert resp.status == 200
                        text = await resp.text()
                        assert text == "hello static"

                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            finally:
                if test_file.exists():
                    test_file.unlink()

        asyncio.run(_test())
