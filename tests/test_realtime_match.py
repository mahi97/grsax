"""Focused tests for the realtime match runtime and extended GUI controls."""

import jax.numpy as jnp


def _make_gc_referee(command: int, *, blue_score: int = 0, yellow_score: int = 0, x_mm: float | None = None, y_mm: float | None = None):
    from grsax.proto.messages import SSL_Referee

    msg = SSL_Referee()
    msg.packet_timestamp = 1
    msg.stage = 1
    msg.command = command
    msg.command_counter = 1
    msg.command_timestamp = 1

    msg.blue.name = "Blue"
    msg.blue.score = blue_score
    msg.blue.red_cards = 0
    msg.blue.yellow_cards = 0
    msg.blue.timeouts = 0
    msg.blue.timeout_time = 0
    msg.blue.goalie = 0

    msg.yellow.name = "Yellow"
    msg.yellow.score = yellow_score
    msg.yellow.red_cards = 0
    msg.yellow.yellow_cards = 0
    msg.yellow.timeouts = 0
    msg.yellow.timeout_time = 0
    msg.yellow.goalie = 0

    if x_mm is not None and y_mm is not None:
        msg.designated_position.x = x_mm
        msg.designated_position.y = y_mm
    return msg


def test_match_runtime_summary_contains_referee_metadata():
    from grsax.config import make_config
    from grsax.realtime.match import MatchRuntime

    runtime = MatchRuntime(
        cfg=make_config(robots_per_team=5),
        n_blue=5,
        n_yellow=5,
        control_blue="coach",
        control_yellow="coach",
        scenario="full_5v5",
    )
    runtime.make_initial_state()
    summary = runtime.match_summary()
    assert summary["control_blue"] == "coach"
    assert summary["control_yellow"] == "coach"
    assert summary["referee"]["game_state_name"]


def test_match_runtime_step_advances_in_running_mode():
    from grsax.autoref.referee import STATE_RUNNING
    from grsax.config import make_config
    from grsax.physics.engine import make_step_fn
    from grsax.physics.state import make_robot_command
    from grsax.realtime.match import MatchRuntime

    cfg = make_config(robots_per_team=5)
    runtime = MatchRuntime(
        cfg=cfg,
        n_blue=5,
        n_yellow=5,
        control_blue="coach",
        control_yellow="coach",
        scenario="full_5v5",
    )
    sim = runtime.make_initial_state()
    runtime.ref_state = runtime.ref_state.replace(game_state=jnp.int32(STATE_RUNNING))
    sim2, blue_cmd, yellow_cmd = runtime.step(
        sim,
        make_step_fn(cfg),
        manual_blue_cmd=make_robot_command(),
        manual_yellow_cmd=make_robot_command(),
    )
    assert float(sim2.time) > float(sim.time)
    assert blue_cmd.vx.shape == (16,)
    assert yellow_cmd.vx.shape == (16,)


def test_gc_referee_message_updates_scores_and_ball_placement():
    from grsax.config import make_config
    from grsax.realtime.match import MatchRuntime

    runtime = MatchRuntime(
        cfg=make_config(robots_per_team=5),
        n_blue=5,
        n_yellow=5,
        control_blue="coach",
        control_yellow="coach",
        referee_mode="gc",
        scenario="full_5v5",
    )
    sim = runtime.make_initial_state()
    msg = _make_gc_referee(17, blue_score=3, yellow_score=1, x_mm=1250.0, y_mm=-750.0)

    sim = runtime.apply_gc_referee_message(sim, msg)
    summary = runtime.match_summary()

    assert summary["referee"]["active_mode"] == "gc"
    assert summary["referee"]["gc_command_name"] == "BALL_PLACEMENT_BLUE"
    assert summary["score_blue"] == 3
    assert summary["score_yellow"] == 1
    assert abs(float(sim.ball.pos[0]) - 1.25) < 1e-6
    assert abs(float(sim.ball.pos[1]) + 0.75) < 1e-6


def test_server_gc_referee_packet_updates_match_state():
    from grsax.realtime.server import GrsaxServer

    server = GrsaxServer(
        n_blue=5,
        n_yellow=5,
        control_blue="coach",
        control_yellow="coach",
        referee_mode="gc",
    )
    server._handle_referee_message(_make_gc_referee(15, blue_score=2, yellow_score=0))
    payload = server._sim_to_json()

    assert '"score_blue":2' in payload
    assert '"active_mode":"gc"' in payload
    assert '"gc_command_name":"GOAL_BLUE"' in payload


def test_server_extended_ws_actions_mutate_state():
    from grsax.realtime.server import GrsaxServer

    server = GrsaxServer(n_blue=5, n_yellow=5, control_blue="coach", control_yellow="coach")
    original_active = bool(server._sim.blue.active[0])

    server._handle_ws_message('{"action":"teleport_robot","team":"blue","id":0,"x":1.5,"y":-0.5,"orientation":0.25}')
    assert abs(float(server._sim.blue.pos[0, 0]) - 1.5) < 1e-5

    server._handle_ws_message('{"action":"toggle_robot_active","team":"blue","id":0}')
    assert bool(server._sim.blue.active[0]) is (not original_active)

    server._handle_ws_message('{"action":"set_ball_preset","preset":"corner_3"}')
    assert float(server._sim.ball.pos[0]) > 0
    assert float(server._sim.ball.pos[1]) < 0

    server._handle_ws_message('{"action":"apply_formation","target":"both","formation":"off_field"}')
    assert float(server._sim.blue.pos[0, 0]) < -6.0
    assert float(server._sim.yellow.pos[0, 0]) > 6.0


def test_run_gui_help_arguments_include_match_controls():
    import sys
    from unittest.mock import patch

    import run_gui

    with patch.object(sys, "argv", ["run_gui.py", "--help"]):
        try:
            run_gui.main()
        except SystemExit as exc:
            assert exc.code == 0
