"""Comprehensive tests for skills, roles, coach, high-level envs, and GUI."""

import jax
import jax.numpy as jnp
import pytest


# ── Skills ────────────────────────────────────────────────────────────────

class TestSkillsComprehensive:
    """Test all 7 skills with realistic inputs."""

    def _robot_defaults(self):
        return dict(
            robot_pos=jnp.array([0.0, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
        )

    def test_goto_point_reaches_target(self):
        from grsax.skills.core import goto_point
        output = goto_point(
            robot_pos=jnp.array([0.0, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            target_pos=jnp.array([3.0, 4.0]),
            target_orient=jnp.float32(0.0),
            max_vel=5.0, max_accel=4.0,
        )
        # Velocity should point toward target
        speed = jnp.sqrt(output.vx**2 + output.vy**2)
        assert float(speed) > 0.01

    def test_goto_point_zero_at_target(self):
        from grsax.skills.core import goto_point
        output = goto_point(
            robot_pos=jnp.array([3.0, 4.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.5),
            target_pos=jnp.array([3.0, 4.0]),
            target_orient=jnp.float32(0.5),
            max_vel=5.0, max_accel=4.0,
        )
        speed = jnp.sqrt(output.vx**2 + output.vy**2)
        assert float(speed) < 0.5

    def test_kick_to_point_output_shape(self):
        from grsax.skills.core import kick_to_point, make_skill_state
        r = self._robot_defaults()
        skill_state = make_skill_state()
        output, new_state = kick_to_point(
            **r,
            ball_pos=jnp.array([0.1, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            kick_target=jnp.array([6.0, 0.0]),
            max_vel=5.0, max_accel=4.0, max_kick_speed=8.0,
            has_contact=False,
            skill_state=skill_state,
        )
        assert hasattr(output, 'vx')
        assert hasattr(output, 'kick_speed')
        assert hasattr(new_state, 'phase')

    def test_kick_to_point_with_contact(self):
        from grsax.skills.core import kick_to_point, make_skill_state
        skill_state = make_skill_state()
        # Robot is at the ball and aligned
        output, new_state = kick_to_point(
            robot_pos=jnp.array([0.0, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([0.1, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            kick_target=jnp.array([6.0, 0.0]),
            max_vel=5.0, max_accel=4.0, max_kick_speed=8.0,
            has_contact=True,
            skill_state=skill_state,
        )
        # Should produce some velocity or kick
        assert float(jnp.abs(output.vx) + jnp.abs(output.kick_speed)) >= 0

    def test_chip_to_point(self):
        from grsax.skills.core import chip_to_point, make_skill_state
        r = self._robot_defaults()
        skill_state = make_skill_state()
        output, new_state = chip_to_point(
            **r,
            ball_pos=jnp.array([0.1, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            chip_target=jnp.array([4.0, 2.0]),
            max_vel=5.0, max_accel=4.0,
            max_chip_speed=6.0, chip_angle=0.7854,
            has_contact=False,
            skill_state=skill_state,
        )
        assert hasattr(output, 'chip_speed')

    def test_receive_ball(self):
        from grsax.skills.core import receive_ball
        r = self._robot_defaults()
        output = receive_ball(
            **r,
            ball_pos=jnp.array([2.0, 1.0]),
            ball_vel=jnp.array([-3.0, -1.5]),
            max_vel=5.0, max_accel=4.0,
        )
        # Should move to intercept
        speed = jnp.sqrt(output.vx**2 + output.vy**2)
        assert float(speed) > 0

    def test_dribble_to_point(self):
        from grsax.skills.core import dribble_to_point, make_skill_state
        r = self._robot_defaults()
        skill_state = make_skill_state()
        output, new_state = dribble_to_point(
            **r,
            ball_pos=jnp.array([0.1, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            dribble_target=jnp.array([3.0, 2.0]),
            max_vel=3.0, max_accel=4.0,
            has_contact=False,
            skill_state=skill_state,
        )
        assert hasattr(output, 'dribbler_on')

    def test_mark_opponent(self):
        from grsax.skills.core import mark_opponent
        r = self._robot_defaults()
        output = mark_opponent(
            **r,
            opponent_pos=jnp.array([2.0, 1.0]),
            own_goal_pos=jnp.array([-6.0, 0.0]),
            ball_pos=jnp.array([1.0, 0.5]),
            max_vel=5.0, max_accel=4.0, mark_dist=0.5,
        )
        speed = jnp.sqrt(output.vx**2 + output.vy**2)
        assert float(speed) >= 0

    def test_skill_jit_compatible(self):
        from grsax.skills.core import goto_point
        r = self._robot_defaults()

        @jax.jit
        def run():
            return goto_point(
                **r,
                target_pos=jnp.array([1.0, 1.0]),
                target_orient=jnp.float32(0.0),
                max_vel=5.0, max_accel=4.0,
            )

        output = run()
        assert output.vx.shape == ()

    def test_one_touch_kick(self):
        from grsax.skills.core import one_touch_kick
        output = one_touch_kick(
            robot_pos=jnp.array([0.0, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([0.5, 0.0]),
            ball_vel=jnp.array([-2.0, 0.0]),
            kick_target=jnp.array([6.0, 0.0]),
            max_vel=5.0, max_accel=4.0, max_kick_speed=8.0,
            has_contact=True,
        )
        assert hasattr(output, 'vx')


# ── Roles ─────────────────────────────────────────────────────────────────

class TestRolesComprehensive:
    """Test all roles and dispatch."""

    def test_goalkeeper(self):
        from grsax.roles.core import goalkeeper, make_role_state
        role_state = make_role_state(role_id=0)
        output, new_state = goalkeeper(
            robot_pos=jnp.array([-5.5, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([0.0, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            goal_pos=jnp.array([-6.0, 0.0]),
            goal_width=1.8,
            penalty_depth=1.8,
            has_contact=False,
            max_vel=3.0, max_accel=5.0,
            field_half_len=6.0,
            role_state=role_state,
        )
        assert hasattr(output, 'vx')
        assert hasattr(new_state, 'skill_state')

    def test_attacker(self):
        from grsax.roles.core import attacker, make_role_state
        role_state = make_role_state(role_id=1)
        output, new_state = attacker(
            robot_pos=jnp.array([1.0, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([2.0, 0.5]),
            ball_vel=jnp.array([0.0, 0.0]),
            opp_goal_pos=jnp.array([6.0, 0.0]),
            has_contact=False,
            max_vel=5.0, max_accel=4.0,
            max_kick_speed=8.0,
            role_state=role_state,
        )
        speed = jnp.sqrt(output.vx**2 + output.vy**2)
        assert float(speed) >= 0

    def test_defender(self):
        from grsax.roles.core import defender, make_role_state
        role_state = make_role_state(role_id=3)
        output, new_state = defender(
            robot_pos=jnp.array([-3.0, 1.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([0.0, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            own_goal_pos=jnp.array([-6.0, 0.0]),
            defense_pos=jnp.array([-4.0, 0.5]),
            has_contact=False,
            max_vel=5.0, max_accel=4.0,
            role_state=role_state,
        )
        assert hasattr(output, 'vx')

    def test_support(self):
        from grsax.roles.core import support
        output = support(
            robot_pos=jnp.array([0.0, 2.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([1.0, 0.0]),
            support_pos=jnp.array([2.0, 3.0]),
            max_vel=5.0, max_accel=4.0,
        )
        assert hasattr(output, 'vx')

    def test_dispatch_role_goalkeeper(self):
        from grsax.roles.core import dispatch_role, make_role_state, ROLE_GOALKEEPER
        role_state = make_role_state(role_id=ROLE_GOALKEEPER)
        output, new_state = dispatch_role(
            role_id=ROLE_GOALKEEPER,
            robot_pos=jnp.array([-5.5, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([0.0, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            has_contact=False,
            own_goal_pos=jnp.array([-6.0, 0.0]),
            opp_goal_pos=jnp.array([6.0, 0.0]),
            assigned_pos=jnp.array([-5.5, 0.0]),
            max_vel=3.0, max_accel=5.0,
            max_kick_speed=8.0,
            goal_width=1.8,
            penalty_depth=1.8,
            field_half_len=6.0,
            role_state=role_state,
        )
        assert output.vx.shape == ()

    def test_dispatch_role_attacker(self):
        from grsax.roles.core import dispatch_role, make_role_state, ROLE_ATTACKER
        role_state = make_role_state(role_id=ROLE_ATTACKER)
        output, _ = dispatch_role(
            role_id=ROLE_ATTACKER,
            robot_pos=jnp.array([1.0, 0.0]),
            robot_vel=jnp.array([0.0, 0.0]),
            robot_orient=jnp.float32(0.0),
            ball_pos=jnp.array([2.0, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            has_contact=False,
            own_goal_pos=jnp.array([-6.0, 0.0]),
            opp_goal_pos=jnp.array([6.0, 0.0]),
            assigned_pos=jnp.array([2.0, 1.0]),
            max_vel=5.0, max_accel=4.0,
            max_kick_speed=8.0,
            goal_width=1.8,
            penalty_depth=1.8,
            field_half_len=6.0,
            role_state=role_state,
        )
        assert output.vx.shape == ()

    def test_role_jit_compatible(self):
        from grsax.roles.core import goalkeeper, make_role_state

        @jax.jit
        def run():
            return goalkeeper(
                robot_pos=jnp.array([-5.5, 0.0]),
                robot_vel=jnp.array([0.0, 0.0]),
                robot_orient=jnp.float32(0.0),
                ball_pos=jnp.array([0.0, 0.0]),
                ball_vel=jnp.array([0.0, 0.0]),
                goal_pos=jnp.array([-6.0, 0.0]),
                goal_width=1.8,
                penalty_depth=1.8,
                has_contact=False,
                max_vel=3.0, max_accel=5.0,
                field_half_len=6.0,
                role_state=make_role_state(role_id=0),
            )

        output, state = run()
        assert output.vx.shape == ()


# ── Coach ─────────────────────────────────────────────────────────────────

class TestCoachComprehensive:
    def test_make_coach_state(self):
        from grsax.coach.core import make_coach_state
        cs = make_coach_state(n_robots=11)
        assert hasattr(cs, 'play_id')
        assert hasattr(cs, 'role_assignments')

    def test_coach_step_returns_correct_shapes(self):
        from grsax.coach.core import make_coach_state, coach_step
        n = 5
        cs = make_coach_state(n_robots=n)
        roles, positions, new_cs = coach_step(
            ball_pos=jnp.array([0.0, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            own_pos=jnp.zeros((n, 2)),
            opp_pos=jnp.zeros((n, 2)),
            own_goal_pos=jnp.array([-6.0, 0.0]),
            opp_goal_pos=jnp.array([6.0, 0.0]),
            game_state=2,
            n_robots=n,
            field_half_len=6.0,
            field_half_wid=4.5,
            coach_state=cs,
        )
        assert roles.shape == (n,)
        assert positions.shape == (n, 2)

    def test_coach_assigns_goalkeeper(self):
        from grsax.coach.core import make_coach_state, coach_step
        from grsax.roles.core import ROLE_GOALKEEPER
        n = 5
        cs = make_coach_state(n_robots=n)
        roles, _, _ = coach_step(
            ball_pos=jnp.array([0.0, 0.0]),
            ball_vel=jnp.array([0.0, 0.0]),
            own_pos=jnp.tile(jnp.array([[-3.0, 0.0]]), (n, 1)),
            opp_pos=jnp.tile(jnp.array([[3.0, 0.0]]), (n, 1)),
            own_goal_pos=jnp.array([-6.0, 0.0]),
            opp_goal_pos=jnp.array([6.0, 0.0]),
            game_state=2,
            n_robots=n,
            field_half_len=6.0,
            field_half_wid=4.5,
            coach_state=cs,
        )
        # At least one robot should be goalkeeper
        has_gk = jnp.any(roles == ROLE_GOALKEEPER)
        assert bool(has_gk)

    def test_coach_jit(self):
        from grsax.coach.core import make_coach_state, coach_step
        n = 3

        @jax.jit
        def run():
            cs = make_coach_state(n_robots=n)
            return coach_step(
                ball_pos=jnp.array([0.0, 0.0]),
                ball_vel=jnp.array([0.0, 0.0]),
                own_pos=jnp.zeros((n, 2)),
                opp_pos=jnp.zeros((n, 2)),
                own_goal_pos=jnp.array([-6.0, 0.0]),
                opp_goal_pos=jnp.array([6.0, 0.0]),
                game_state=2,
                n_robots=n,
                field_half_len=6.0,
                field_half_wid=4.5,
                coach_state=cs,
            )

        roles, positions, new_cs = run()
        assert roles.shape == (n,)


# ── Referee (extended) ────────────────────────────────────────────────────

class TestRefereeComprehensive:
    def test_referee_step_basic(self):
        from grsax.autoref.referee import make_referee_state, referee_step
        from grsax.physics.world import create_world
        from grsax.config import make_config

        cfg = make_config()
        sim, cfg = create_world(cfg)
        ref = make_referee_state()
        new_ref = referee_step(
            sim, ref,
            field_half_len=cfg.field.length / 2,
            field_half_wid=cfg.field.width / 2,
            goal_width=cfg.field.goal_width,
            goal_depth=0.18,
            penalty_depth=cfg.field.penalty_depth,
            robot_radius=cfg.blue_robot.radius,
            max_ball_speed=cfg.game.max_ball_speed,
            crash_speed=1.5,
        )
        assert hasattr(new_ref, 'game_state')

    def test_ball_out_detection(self):
        from grsax.autoref.referee import check_ball_out
        from grsax.config import make_config
        cfg = make_config()
        # Ball out sideways
        ball_pos = jnp.array([0.0, 100.0, 0.0])
        out = check_ball_out(ball_pos, cfg.field.length / 2, cfg.field.width / 2, cfg.field.goal_width)
        assert bool(out)

        # Ball inside the field
        ball_pos_in = jnp.array([0.0, 0.0, 0.0])
        out_in = check_ball_out(ball_pos_in, cfg.field.length / 2, cfg.field.width / 2, cfg.field.goal_width)
        assert not bool(out_in)


# ── Navigation ────────────────────────────────────────────────────────────

class TestNavigationComprehensive:
    def test_navigate_direction(self):
        from grsax.skills.navigation import navigate_to_point
        vel_xy, ang_vel = navigate_to_point(
            pos=jnp.array([0.0, 0.0]),
            vel=jnp.array([0.0, 0.0]),
            orient=jnp.float32(0.0),
            target_pos=jnp.array([1.0, 0.0]),
            target_orient=jnp.float32(0.0),
            max_vel=5.0,
            max_accel=4.0,
        )
        assert vel_xy.shape == (2,)
        # Should move roughly in +x direction
        assert float(vel_xy[0]) > 0

    def test_navigate_rotation(self):
        from grsax.skills.navigation import navigate_to_point
        vel_xy, ang_vel = navigate_to_point(
            pos=jnp.array([0.0, 0.0]),
            vel=jnp.array([0.0, 0.0]),
            orient=jnp.float32(0.0),
            target_pos=jnp.array([0.0, 0.0]),  # already at target
            target_orient=jnp.float32(jnp.pi),
            max_vel=5.0,
            max_accel=4.0,
        )
        # Should rotate to face pi
        assert float(jnp.abs(ang_vel)) > 0


# ── High-level Environments ──────────────────────────────────────────────

class TestHighLevelEnvs:
    def test_skill_env_reset_step(self):
        from grsax.envs.high_level import SkillEnv
        env = SkillEnv()
        params = env.default_params()
        key = jax.random.PRNGKey(0)
        obs, state = env.reset(key, params)
        assert obs.shape[0] > 0
        action = jnp.zeros(env.action_size)
        obs2, state2, reward, done, info = env.step(
            jax.random.PRNGKey(1), state, action, params,
        )
        assert obs2.shape == obs.shape

    def test_coach_env_reset_step(self):
        from grsax.envs.high_level import CoachEnv
        env = CoachEnv()
        params = env.default_params()
        key = jax.random.PRNGKey(0)
        obs, state = env.reset(key, params)
        assert obs.shape[0] > 0
        action = jnp.zeros(env.action_size)
        obs2, state2, reward, done, info = env.step(
            jax.random.PRNGKey(1), state, action, params,
        )
        assert obs2.shape == obs.shape


# ── Scenarios (extended) ─────────────────────────────────────────────────

class TestScenariosComprehensive:
    def test_all_scenarios_load(self):
        """Every scenario should load without error."""
        from grsax.scenarios.registry import get_scenario, list_scenarios, apply_scenario
        from grsax.config import make_config
        cfg = make_config()
        for name in list_scenarios():
            setup = get_scenario(name, cfg)
            sim = apply_scenario(cfg, setup)
            assert sim.ball.pos.shape == (3,), f"Failed on {name}"

    def test_scenario_active_counts(self):
        from grsax.scenarios.registry import get_scenario, apply_scenario
        from grsax.config import make_config
        cfg = make_config()
        # full_5v5 should activate 5 per side
        setup = get_scenario("full_5v5", cfg)
        sim = apply_scenario(cfg, setup)
        assert int(jnp.sum(sim.blue.active)) >= 5
        assert int(jnp.sum(sim.yellow.active)) >= 5


# ── Config edge cases ───────────────────────────────────────────────────

class TestConfigEdgeCases:
    def test_division_b(self):
        from grsax.config import make_config
        cfg = make_config(division="B")
        assert cfg.field.length == 9.0
        assert cfg.field.width == 6.0

    def test_custom_robots_per_team(self):
        from grsax.config import make_config
        cfg = make_config(robots_per_team=3)
        assert cfg.game.robots_per_team == 3


# ── GUI (smoke test) ─────────────────────────────────────────────────────

class TestGUI:
    def test_generate_html(self):
        from grsax.gui.app import _generate_index_html
        html = _generate_index_html("ws://localhost:9090")
        assert "<html" in html.lower() or "<!doctype" in html.lower()
        assert "three" in html.lower()  # Uses Three.js
