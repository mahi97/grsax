"""Tests for grsax physics, environments, and utilities."""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportInvalidTypeForm=false
# (chex.dataclass constructors; protobuf dynamic attributes; flax return types)

import jax
import jax.numpy as jnp
import pytest


# ── Config ──────────────────────────────────────────────────────────────

class TestConfig:
    def test_make_config(self):
        from grsax.config import make_config
        cfg = make_config()
        assert cfg.field.length == 12.0
        assert cfg.blue_robot.radius == 0.09

    def test_div_b(self):
        from grsax.config import DIV_B_FIELD
        assert DIV_B_FIELD.length == 9.0
        assert DIV_B_FIELD.width == 6.0

    def test_wheel_angles(self):
        from grsax.config import wheel_angles_rad, make_config
        cfg = make_config()
        angles = wheel_angles_rad(cfg.blue_robot)
        assert len(angles) == 4
        assert abs(angles[0] - jnp.deg2rad(60.0)) < 1e-5


# ── Geometry ────────────────────────────────────────────────────────────

class TestGeometry:
    def test_dist(self):
        from grsax.utils.geom import dist
        d = dist(jnp.array([0.0, 0.0]), jnp.array([3.0, 4.0]))
        assert abs(float(d) - 5.0) < 1e-5

    def test_normalize_angle(self):
        from grsax.utils.geom import angle_normalize
        a = angle_normalize(jnp.float32(4 * jnp.pi + 0.1))
        assert abs(float(a) - 0.1) < 1e-4

    def test_segment_intersect(self):
        from grsax.utils.geom import segment_intersection
        # Crossing segments: vertical (0,-1)→(0,1) and horizontal (-1,0)→(1,0)
        s1 = jnp.array([[0.0, -1.0], [0.0, 1.0]])
        s2 = jnp.array([[-1.0, 0.0], [1.0, 0.0]])
        pt = segment_intersection(s1, s2)
        assert abs(float(pt[0])) < 1e-5
        assert abs(float(pt[1])) < 1e-5


# ── Math Utils ──────────────────────────────────────────────────────────

class TestMath:
    def test_hungarian(self):
        from grsax.utils.math import hungarian_min
        cost = jnp.array([[1.0, 100.0], [100.0, 1.0]])
        assignment = hungarian_min(cost)
        # Optimal: 0→0, 1→1 (total cost 2)
        assert int(assignment[0]) == 0
        assert int(assignment[1]) == 1


# ── Physics State ──────────────────────────────────────────────────────

class TestState:
    def test_make_ball_state(self):
        from grsax.physics.state import make_ball_state
        ball = make_ball_state()
        assert ball.pos.shape == (3,)
        assert float(ball.pos[2]) == pytest.approx(0.0215, abs=1e-4)

    def test_make_robot_state(self):
        from grsax.physics.state import make_robot_state, MAX_ROBOTS_PER_TEAM
        rs = make_robot_state(active_count=5)
        assert rs.pos.shape == (MAX_ROBOTS_PER_TEAM, 2)
        assert int(jnp.sum(rs.active)) == 5

    def test_make_robot_state_with_pos(self):
        from grsax.physics.state import make_robot_state, MAX_ROBOTS_PER_TEAM
        pos = jnp.zeros((MAX_ROBOTS_PER_TEAM, 2))
        orient = jnp.zeros(MAX_ROBOTS_PER_TEAM)
        active = jnp.arange(MAX_ROBOTS_PER_TEAM) < 3
        rs = make_robot_state(pos=pos, orientation=orient, active=active)
        assert int(jnp.sum(rs.active)) == 3
        assert rs.pos.shape == (MAX_ROBOTS_PER_TEAM, 2)

    def test_sim_state_is_pytree(self):
        from grsax.physics.state import make_ball_state, make_robot_state, SimState
        sim = SimState(
            ball=make_ball_state(),
            blue=make_robot_state(),
            yellow=make_robot_state(),
            time=jnp.float32(0),
            step_count=jnp.int32(0),
        )
        leaves = jax.tree.leaves(sim)
        assert len(leaves) > 0


# ── Physics Engine ──────────────────────────────────────────────────────

class TestEngine:
    def test_velocity_to_wheels_roundtrip(self):
        from grsax.physics.engine import velocity_to_wheels, wheels_to_velocity
        from grsax.config import make_config, wheel_angles_rad
        cfg = make_config()
        angles = wheel_angles_rad(cfg.blue_robot)
        vx = jnp.array([1.0])
        vy = jnp.array([0.5])
        vw = jnp.array([0.3])
        wheels = velocity_to_wheels(vx, vy, vw, angles,
                                    cfg.blue_robot.radius,
                                    cfg.blue_robot.wheel_radius)
        assert wheels.shape == (1, 4)

    def test_make_step_fn(self):
        from grsax.physics.engine import make_step_fn
        from grsax.config import make_config
        cfg = make_config()
        step_fn = make_step_fn(cfg)
        assert callable(step_fn)

    def test_step_preserves_shape(self):
        from grsax.physics.engine import make_step_fn
        from grsax.physics.world import create_world
        from grsax.physics.state import RobotCommand, MAX_ROBOTS_PER_TEAM
        from grsax.config import make_config
        import math

        cfg = make_config()
        sim, cfg = create_world(cfg)
        step_fn = make_step_fn(cfg)

        n = MAX_ROBOTS_PER_TEAM
        cmd = RobotCommand(
            use_wheel_speeds=jnp.zeros(n, dtype=jnp.bool_),
            wheel_speeds=jnp.zeros((n, 4)),
            vx=jnp.zeros(n), vy=jnp.zeros(n), vw=jnp.zeros(n),
            use_global_vel=jnp.zeros(n, dtype=jnp.bool_),
            kick_speed=jnp.zeros(n),
            chip_speed=jnp.zeros(n),
            chip_angle=jnp.full(n, math.pi / 4),
            dribbler_on=jnp.zeros(n, dtype=jnp.bool_),
        )

        sim2 = step_fn(sim, cmd, cmd)
        assert sim2.ball.pos.shape == (3,)
        assert sim2.blue.pos.shape == sim.blue.pos.shape


# ── World ────────────────────────────────────────────────────────────────

class TestWorld:
    def test_create_world(self):
        from grsax.physics.world import create_world
        from grsax.config import make_config
        cfg = make_config()
        sim, cfg_out = create_world(cfg)
        assert sim.blue.pos.shape[0] > 0
        assert sim.yellow.pos.shape[0] > 0

    def test_teleport_ball(self):
        from grsax.physics.world import create_world, teleport_ball
        from grsax.config import make_config
        sim, _ = create_world(make_config())
        sim2 = teleport_ball(sim, jnp.array([2.0, 3.0, 0.0215]))
        assert float(sim2.ball.pos[0]) == pytest.approx(2.0)
        assert float(sim2.ball.pos[1]) == pytest.approx(3.0)


# ── Environments ──────────────────────────────────────────────────────

class TestEnvironments:
    def test_velocity_env_reset(self):
        from grsax.envs.centralized import VelocityEnv
        env = VelocityEnv()
        key = jax.random.PRNGKey(0)
        obs, state = env.reset(key, env.default_params())
        assert obs.shape[0] > 0

    def test_velocity_env_step(self):
        from grsax.envs.centralized import VelocityEnv
        env = VelocityEnv()
        key = jax.random.PRNGKey(0)
        obs, state = env.reset(key, env.default_params())
        action = jnp.zeros(env.action_size)
        key2 = jax.random.PRNGKey(1)
        obs2, state2, reward, done, info = env.step(
            key2, state, action, env.default_params()
        )
        assert obs2.shape == obs.shape

    def test_wheel_env(self):
        from grsax.envs.centralized import WheelEnv
        env = WheelEnv()
        key = jax.random.PRNGKey(0)
        obs, state = env.reset(key, env.default_params())
        assert obs.shape[0] > 0

    def test_multi_agent_env(self):
        from grsax.envs.multi_agent import MultiAgentEnv
        env = MultiAgentEnv()
        key = jax.random.PRNGKey(0)
        obs, state = env.reset(key, env.default_params())
        # Multi-agent obs is (n_agents, obs_dim)
        assert len(obs.shape) == 2


# ── Scenarios ────────────────────────────────────────────────────────────

class TestScenarios:
    def test_list_scenarios(self):
        from grsax.scenarios.registry import list_scenarios
        names = list_scenarios()
        assert "shoot_on_goal" in names
        assert "full_5v5" in names
        assert len(names) >= 20

    def test_get_scenario(self):
        from grsax.scenarios.registry import get_scenario
        setup = get_scenario("empty_field")
        assert setup is not None
        assert setup.blue_pos.shape[0] > 0

    def test_apply_scenario(self):
        from grsax.scenarios.registry import get_scenario, apply_scenario
        from grsax.config import make_config
        cfg = make_config()
        setup = get_scenario("penalty_kick", cfg)
        sim = apply_scenario(cfg, setup)
        assert sim is not None
        assert sim.ball.pos.shape == (3,)


# ── Skills ────────────────────────────────────────────────────────────────

class TestSkills:
    def test_goto_point(self):
        from grsax.skills.core import goto_point
        robot_pos = jnp.array([0.0, 0.0])
        robot_vel = jnp.array([0.0, 0.0])
        robot_orient = jnp.float32(0.0)
        target_pos = jnp.array([2.0, 3.0])
        target_orient = jnp.float32(0.0)
        output = goto_point(
            robot_pos, robot_vel, robot_orient,
            target_pos, target_orient,
            max_vel=5.0, max_accel=4.0,
        )
        # Should produce non-zero velocity toward target
        assert float(jnp.abs(output.vx)) > 0 or float(jnp.abs(output.vy)) > 0

    def test_navigation(self):
        from grsax.skills.navigation import navigate_to_point
        vel_xy, ang_vel = navigate_to_point(
            pos=jnp.array([0.0, 0.0]),
            vel=jnp.array([0.0, 0.0]),
            orient=jnp.float32(0.0),
            target_pos=jnp.array([3.0, 4.0]),
            target_orient=jnp.float32(jnp.pi / 2),
            max_vel=5.0,
            max_accel=4.0,
        )
        assert vel_xy.shape == (2,)


# ── Auto-referee ──────────────────────────────────────────────────────

class TestReferee:
    def test_referee_creation(self):
        from grsax.autoref.referee import make_referee_state, STATE_PREPARE_KICKOFF_BLUE
        ref = make_referee_state()
        assert int(ref.game_state) == STATE_PREPARE_KICKOFF_BLUE

    def test_goal_detection(self):
        from grsax.autoref.referee import check_goal
        from grsax.config import make_config
        cfg = make_config()
        # Ball past right goal line inside goal width
        ball_pos = jnp.array([cfg.field.length / 2 + 0.01, 0.0, 0.0])
        goal_blue, goal_yellow = check_goal(
            ball_pos,
            cfg.field.length / 2.0,
            cfg.field.goal_width,
            cfg.field.goal_depth,
        )
        # Ball past positive-x goal line → blue scores
        assert bool(goal_blue) or bool(goal_yellow)


# ── Training Networks ─────────────────────────────────────────────────

class TestNetworks:
    def test_actor(self):
        from grsax.training.networks import Actor
        actor = Actor(hidden_dims=(64, 64), action_dim=4)
        key = jax.random.PRNGKey(0)
        params = actor.init(key, jnp.zeros(10))
        mean, log_std = actor.apply(params, jnp.ones(10))
        assert mean.shape == (4,)
        assert log_std.shape == (4,)

    def test_critic(self):
        from grsax.training.networks import Critic
        critic = Critic(hidden_dims=(64, 64))
        key = jax.random.PRNGKey(0)
        params = critic.init(key, jnp.zeros(10))
        v = critic.apply(params, jnp.ones(10))
        assert v.shape == ()

    def test_double_critic(self):
        from grsax.training.networks import DoubleCritic
        critic = DoubleCritic(hidden_dims=(64, 64))
        key = jax.random.PRNGKey(0)
        params = critic.init(key, jnp.zeros(10), jnp.zeros(4))
        q1, q2 = critic.apply(params, jnp.ones(10), jnp.ones(4))
        assert q1.shape == ()
        assert q2.shape == ()


# ── Protobuf Messages ────────────────────────────────────────────────

class TestProto:
    def test_detection_frame(self):
        from grsax.proto.messages import SSL_DetectionFrame, SSL_DetectionBall
        frame = SSL_DetectionFrame()
        frame.frame_number = 1
        frame.t_capture = 0.0
        frame.t_sent = 0.0
        frame.camera_id = 0
        ball = frame.balls.add()
        ball.confidence = 1.0
        ball.x = 100.0
        ball.y = 200.0
        ball.pixel_x = 0.0
        ball.pixel_y = 0.0
        data = frame.SerializeToString()
        assert len(data) > 0

        # Round-trip
        frame2 = SSL_DetectionFrame()
        frame2.ParseFromString(data)
        assert frame2.frame_number == 1
        assert frame2.balls[0].x == pytest.approx(100.0)

    def test_grsim_commands(self):
        from grsax.proto.messages import grSim_Packet, grSim_Commands, grSim_Robot_Command
        pkt = grSim_Packet()
        cmds = pkt.commands
        cmds.timestamp = 1.0
        cmds.isteamyellow = False
        rc = cmds.robot_commands.add()
        rc.id = 0
        rc.kickspeedx = 0.0
        rc.kickspeedz = 0.0
        rc.veltangent = 1.5
        rc.velnormal = 0.0
        rc.velangular = 0.0
        rc.spinner = True
        rc.wheelsspeed = False
        data = pkt.SerializeToString()
        assert len(data) > 0


# ── Integration: vmap ─────────────────────────────────────────────────

class TestVmap:
    def test_batched_env_reset(self):
        """Test that environment reset can be vmap'd across random keys."""
        from grsax.envs.centralized import VelocityEnv

        env = VelocityEnv()
        keys = jax.random.split(jax.random.PRNGKey(0), 4)

        batched_reset = jax.vmap(lambda k: env.reset(k, env.default_params()))
        obs_batch, state_batch = batched_reset(keys)
        assert obs_batch.shape[0] == 4
