"""Realtime match orchestration for autonomous self-play and referee state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import math

import chex
import jax
import jax.numpy as jnp

from grsax.autoref.referee import (
    FOUL_NONE,
    RefereeState,
    STATE_BALL_PLACEMENT_BLUE,
    STATE_BALL_PLACEMENT_YELLOW,
    STATE_FREE_KICK_BLUE,
    STATE_FREE_KICK_YELLOW,
    STATE_GOAL_BLUE,
    STATE_GOAL_YELLOW,
    STATE_HALT,
    STATE_PREPARE_KICKOFF_BLUE,
    STATE_PREPARE_KICKOFF_YELLOW,
    STATE_PREPARE_PENALTY_BLUE,
    STATE_PREPARE_PENALTY_YELLOW,
    STATE_RUNNING,
    STATE_STOP,
    make_referee_state,
    referee_step,
)
from grsax.coach.core import CoachState, coach_step, make_coach_state
from grsax.config import GrsaxConfig
from grsax.physics.engine import make_step_fn
from grsax.physics.state import (
    MAX_ROBOTS_PER_TEAM,
    BallState,
    RobotCommand,
    RobotState,
    SimState,
    make_ball_state,
    make_robot_command,
    make_robot_state,
    make_sim_state,
)
from grsax.physics.world import kickoff_formation, penalty_formation
from grsax.roles.core import RoleState, dispatch_role, make_role_state
from grsax.scenarios.registry import apply_scenario, get_scenario


CONTROL_MANUAL = "manual"
CONTROL_COACH = "coach"

REFEREE_BUILTIN = "builtin"
REFEREE_GC = "gc"

BALL_PRESET_NAMES = (
    "center",
    "corner_1",
    "corner_2",
    "corner_3",
    "corner_4",
    "penalty_1",
    "penalty_2",
)

FORMATION_NAMES = (
    "kickoff",
    "inside_1",
    "inside_2",
    "penalty_attack",
    "penalty_defend",
    "off_field",
)

STATE_NAMES = {
    STATE_HALT: "HALT",
    STATE_STOP: "STOP",
    STATE_RUNNING: "RUNNING",
    STATE_PREPARE_KICKOFF_BLUE: "PREPARE_KICKOFF_BLUE",
    STATE_PREPARE_KICKOFF_YELLOW: "PREPARE_KICKOFF_YELLOW",
    STATE_PREPARE_PENALTY_BLUE: "PREPARE_PENALTY_BLUE",
    STATE_PREPARE_PENALTY_YELLOW: "PREPARE_PENALTY_YELLOW",
    STATE_BALL_PLACEMENT_BLUE: "BALL_PLACEMENT_BLUE",
    STATE_BALL_PLACEMENT_YELLOW: "BALL_PLACEMENT_YELLOW",
    STATE_GOAL_BLUE: "GOAL_BLUE",
    STATE_GOAL_YELLOW: "GOAL_YELLOW",
    STATE_FREE_KICK_BLUE: "FREE_KICK_BLUE",
    STATE_FREE_KICK_YELLOW: "FREE_KICK_YELLOW",
}

GC_STAGE_NAMES = {
    0: "NORMAL_FIRST_HALF_PRE",
    1: "NORMAL_FIRST_HALF",
    2: "NORMAL_HALF_TIME",
    3: "NORMAL_SECOND_HALF_PRE",
    4: "NORMAL_SECOND_HALF",
    5: "EXTRA_TIME_BREAK",
    6: "EXTRA_FIRST_HALF_PRE",
    7: "EXTRA_FIRST_HALF",
    8: "EXTRA_HALF_TIME",
    9: "EXTRA_SECOND_HALF_PRE",
    10: "EXTRA_SECOND_HALF",
    11: "PENALTY_SHOOTOUT_BREAK",
    12: "PENALTY_SHOOTOUT",
    13: "POST_GAME",
}

GC_COMMAND_NAMES = {
    0: "HALT",
    1: "STOP",
    2: "NORMAL_START",
    3: "FORCE_START",
    4: "PREPARE_KICKOFF_YELLOW",
    5: "PREPARE_KICKOFF_BLUE",
    6: "PREPARE_PENALTY_YELLOW",
    7: "PREPARE_PENALTY_BLUE",
    8: "DIRECT_FREE_YELLOW",
    9: "DIRECT_FREE_BLUE",
    10: "INDIRECT_FREE_YELLOW",
    11: "INDIRECT_FREE_BLUE",
    12: "TIMEOUT_YELLOW",
    13: "TIMEOUT_BLUE",
    14: "GOAL_YELLOW",
    15: "GOAL_BLUE",
    16: "BALL_PLACEMENT_YELLOW",
    17: "BALL_PLACEMENT_BLUE",
}


def _pad_first_axis(arr: jnp.ndarray, max_n: int, width: int | None = None) -> jnp.ndarray:
    """Pad the first axis to MAX_ROBOTS_PER_TEAM."""
    arr = jnp.asarray(arr, dtype=jnp.float32)
    if arr.ndim == 1:
        arr = arr.reshape((-1,))
        padded = jnp.zeros((max_n,), dtype=arr.dtype)
        size = min(arr.shape[0], max_n)
        return padded.at[:size].set(arr[:size])
    if width is not None and arr.shape[-1] != width:
        raise ValueError(f"Expected width {width}, got {arr.shape[-1]}")
    padded = jnp.zeros((max_n, arr.shape[-1]), dtype=arr.dtype)
    size = min(arr.shape[0], max_n)
    return padded.at[:size].set(arr[:size])


def _active_mask(n_active: int) -> jnp.ndarray:
    return jnp.arange(MAX_ROBOTS_PER_TEAM) < n_active


def _team_name(team: int) -> str:
    return "blue" if team == 0 else "yellow"


def _team_index(team: str | int | None) -> int:
    if team in (0, "blue", "BLUE"):
        return 0
    if team in (1, "yellow", "YELLOW"):
        return 1
    raise ValueError(f"Unsupported team identifier: {team}")


def _robot_count(team: RobotState) -> int:
    return int(jnp.sum(team.active))


@dataclass
class MatchRuntime:
    """Owns autonomous team logic, referee state, restarts, and proof output."""

    cfg: GrsaxConfig
    n_blue: int
    n_yellow: int
    control_blue: str = CONTROL_COACH
    control_yellow: str = CONTROL_COACH
    referee_mode: str = REFEREE_BUILTIN
    scenario: str | None = None
    proof_dir: str | None = None

    ref_state: RefereeState = field(default_factory=make_referee_state)
    blue_coach: CoachState | None = None
    yellow_coach: CoachState | None = None
    blue_role_states: list[RoleState] = field(default_factory=list)
    yellow_role_states: list[RoleState] = field(default_factory=list)
    match_time: float = 0.0
    proof_write_every: int = 60
    active_referee_mode: str = field(init=False)
    requested_referee_mode: str = field(init=False)
    gc_stage: int = -1
    gc_command: int = -1

    def __post_init__(self) -> None:
        self.requested_referee_mode = self.referee_mode
        self.active_referee_mode = self.referee_mode
        self._reset_logic_state()

    def _reset_logic_state(self) -> None:
        self.ref_state = make_referee_state()
        self.blue_coach = make_coach_state(self.n_blue)
        self.yellow_coach = make_coach_state(self.n_yellow)
        self.blue_role_states = [make_role_state(role_id=0) for _ in range(self.n_blue)]
        self.yellow_role_states = [make_role_state(role_id=0) for _ in range(self.n_yellow)]
        self.match_time = 0.0
        self.gc_stage = -1
        self.gc_command = -1

    @property
    def proof_path(self) -> Path | None:
        if not self.proof_dir:
            return None
        return Path(self.proof_dir)

    def make_initial_state(self) -> SimState:
        """Create the initial sim state for a full match or named scenario."""
        self._reset_logic_state()
        if self.scenario:
            setup = get_scenario(self.scenario, self.cfg)
            sim = apply_scenario(self.cfg, setup)
            self.n_blue = int(jnp.sum(setup.blue_active))
            self.n_yellow = int(jnp.sum(setup.yellow_active))
            self.blue_coach = make_coach_state(self.n_blue)
            self.yellow_coach = make_coach_state(self.n_yellow)
            self.blue_role_states = [make_role_state(role_id=0) for _ in range(self.n_blue)]
            self.yellow_role_states = [make_role_state(role_id=0) for _ in range(self.n_yellow)]
            return sim
        return self._build_layout_state(
            blue_pos=self._formation_positions(0, "kickoff")[0],
            blue_orient=self._formation_positions(0, "kickoff")[1],
            yellow_pos=self._formation_positions(1, "kickoff")[0],
            yellow_orient=self._formation_positions(1, "kickoff")[1],
            ball_pos=self.ball_preset("center"),
        )

    def _build_layout_state(
        self,
        blue_pos: jnp.ndarray,
        blue_orient: jnp.ndarray,
        yellow_pos: jnp.ndarray,
        yellow_orient: jnp.ndarray,
        ball_pos: jnp.ndarray,
        ball_vel: jnp.ndarray | None = None,
    ) -> SimState:
        ball = make_ball_state(pos=ball_pos, vel=ball_vel if ball_vel is not None else jnp.zeros(3))
        blue = make_robot_state(
            n=MAX_ROBOTS_PER_TEAM,
            pos=_pad_first_axis(blue_pos, MAX_ROBOTS_PER_TEAM, width=2),
            orientation=_pad_first_axis(blue_orient, MAX_ROBOTS_PER_TEAM),
            active=_active_mask(self.n_blue),
        )
        yellow = make_robot_state(
            n=MAX_ROBOTS_PER_TEAM,
            pos=_pad_first_axis(yellow_pos, MAX_ROBOTS_PER_TEAM, width=2),
            orientation=_pad_first_axis(yellow_orient, MAX_ROBOTS_PER_TEAM),
            active=_active_mask(self.n_yellow),
        )
        return make_sim_state(ball=ball, blue=blue, yellow=yellow)

    def _replace_team(
        self,
        sim: SimState,
        team: int,
        pos: jnp.ndarray,
        orient: jnp.ndarray,
        active_count: int | None = None,
    ) -> SimState:
        active_count = self.n_blue if active_count is None and team == 0 else active_count
        active_count = self.n_yellow if active_count is None and team == 1 else active_count
        robots = make_robot_state(
            n=MAX_ROBOTS_PER_TEAM,
            pos=_pad_first_axis(pos, MAX_ROBOTS_PER_TEAM, width=2),
            orientation=_pad_first_axis(orient, MAX_ROBOTS_PER_TEAM),
            active=_active_mask(int(active_count)),
        )
        return sim.replace(blue=robots) if team == 0 else sim.replace(yellow=robots)

    def _formation_positions(self, team: int, formation: str) -> tuple[jnp.ndarray, jnp.ndarray]:
        n = self.n_blue if team == 0 else self.n_yellow
        sign = -1.0 if team == 0 else 1.0
        half_len = self.cfg.field.length / 2.0
        half_wid = self.cfg.field.width / 2.0
        orient = jnp.zeros(n, dtype=jnp.float32) if team == 0 else jnp.full(n, jnp.pi, dtype=jnp.float32)

        if formation in {"kickoff", "inside_1"}:
            pos, orient = kickoff_formation(self.cfg.replace(game=self.cfg.game.replace(robots_per_team=n)), team)
            return pos[:n], orient[:n]
        if formation == "inside_2":
            xs = jnp.linspace(sign * (half_len - 0.6), sign * 0.8, n)
            ys = jnp.linspace(-half_wid * 0.65, half_wid * 0.65, n)
            return jnp.stack([xs, ys[::-1 if team == 0 else 1]], axis=-1), orient
        if formation == "penalty_attack":
            pos, orient = penalty_formation(
                self.cfg.replace(game=self.cfg.game.replace(robots_per_team=n)),
                team,
                is_kicker_team=True,
            )
            return pos[:n], orient[:n]
        if formation == "penalty_defend":
            pos, orient = penalty_formation(
                self.cfg.replace(game=self.cfg.game.replace(robots_per_team=n)),
                team,
                is_kicker_team=False,
            )
            return pos[:n], orient[:n]
        if formation == "off_field":
            xs = jnp.full(n, sign * (half_len + 1.0))
            ys = jnp.linspace(-half_wid - 1.0, half_wid + 1.0, n)
            return jnp.stack([xs, ys], axis=-1), orient
        raise ValueError(f"Unsupported formation: {formation}")

    def ball_preset(self, preset: str) -> jnp.ndarray:
        """Return a named ball placement in field coordinates."""
        half_len = self.cfg.field.length / 2.0
        half_wid = self.cfg.field.width / 2.0
        penalty_x = half_len - self.cfg.field.penalty_point
        positions = {
            "center": jnp.array([0.0, 0.0, self.cfg.ball.radius]),
            "corner_1": jnp.array([-half_len, -half_wid, self.cfg.ball.radius]),
            "corner_2": jnp.array([-half_len, half_wid, self.cfg.ball.radius]),
            "corner_3": jnp.array([half_len, -half_wid, self.cfg.ball.radius]),
            "corner_4": jnp.array([half_len, half_wid, self.cfg.ball.radius]),
            "penalty_1": jnp.array([penalty_x, 0.0, self.cfg.ball.radius]),
            "penalty_2": jnp.array([-penalty_x, 0.0, self.cfg.ball.radius]),
        }
        return positions.get(preset, positions["center"])

    def apply_ball_preset(self, sim: SimState, preset: str) -> SimState:
        pos = self.ball_preset(preset)
        ball = sim.ball.replace(pos=pos, vel=jnp.zeros(3), ang_vel=jnp.zeros(3))
        return sim.replace(ball=ball)

    def apply_formation(self, sim: SimState, target: str, formation: str) -> SimState:
        target_key = target.lower()
        if target_key in {"blue", "both"}:
            pos, orient = self._formation_positions(0, formation)
            sim = self._replace_team(sim, 0, pos, orient, self.n_blue)
        if target_key in {"yellow", "both"}:
            pos, orient = self._formation_positions(1, formation)
            sim = self._replace_team(sim, 1, pos, orient, self.n_yellow)
        return sim

    def teleport_ball(
        self,
        sim: SimState,
        x: float,
        y: float,
        z: float | None = None,
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
    ) -> SimState:
        ball = sim.ball.replace(
            pos=jnp.array([x, y, self.cfg.ball.radius if z is None else z], dtype=jnp.float32),
            vel=jnp.array([vx, vy, vz], dtype=jnp.float32),
            ang_vel=jnp.zeros(3, dtype=jnp.float32),
        )
        return sim.replace(ball=ball)

    def teleport_robot(
        self,
        sim: SimState,
        team: str | int,
        robot_id: int,
        x: float,
        y: float,
        orientation: float | None = None,
    ) -> SimState:
        idx = _team_index(team)
        robots = sim.blue if idx == 0 else sim.yellow
        new_pos = robots.pos.at[robot_id].set(jnp.array([x, y], dtype=jnp.float32))
        new_vel = robots.vel.at[robot_id].set(jnp.zeros(2, dtype=jnp.float32))
        new_orient = robots.orientation
        if orientation is not None:
            new_orient = new_orient.at[robot_id].set(jnp.float32(orientation))
        robots = robots.replace(pos=new_pos, vel=new_vel, orientation=new_orient)
        return sim.replace(blue=robots) if idx == 0 else sim.replace(yellow=robots)

    def reset_robot(self, sim: SimState, team: str | int, robot_id: int) -> SimState:
        idx = _team_index(team)
        pos, orient = self._formation_positions(idx, "kickoff")
        if robot_id >= pos.shape[0]:
            return sim
        return self.teleport_robot(sim, idx, robot_id, float(pos[robot_id, 0]), float(pos[robot_id, 1]), float(orient[robot_id]))

    def toggle_robot_active(self, sim: SimState, team: str | int, robot_id: int) -> SimState:
        idx = _team_index(team)
        robots = sim.blue if idx == 0 else sim.yellow
        active = robots.active.at[robot_id].set(~robots.active[robot_id])
        vel = robots.vel.at[robot_id].set(jnp.zeros(2, dtype=jnp.float32))
        robots = robots.replace(active=active, vel=vel)
        return sim.replace(blue=robots) if idx == 0 else sim.replace(yellow=robots)

    def _coach_commands_for_team(self, sim: SimState, team: int) -> RobotCommand:
        n = self.n_blue if team == 0 else self.n_yellow
        if n <= 0:
            return make_robot_command()

        own = sim.blue if team == 0 else sim.yellow
        opp = sim.yellow if team == 0 else sim.blue
        own_goal_pos = jnp.array(
            [-self.cfg.field.length / 2.0, 0.0] if team == 0 else [self.cfg.field.length / 2.0, 0.0],
            dtype=jnp.float32,
        )
        opp_goal_pos = -own_goal_pos

        coach_state = self.blue_coach if team == 0 else self.yellow_coach
        assert coach_state is not None
        roles, positions, coach_state = coach_step(
            sim.ball.pos[:2],
            sim.ball.vel[:2],
            own.pos[:n, :2],
            opp.pos[:n, :2],
            own_goal_pos,
            opp_goal_pos,
            int(self.ref_state.game_state),
            n,
            self.cfg.field.length / 2.0,
            self.cfg.field.width / 2.0,
            coach_state,
        )
        if team == 0:
            self.blue_coach = coach_state
            role_states = self.blue_role_states
        else:
            self.yellow_coach = coach_state
            role_states = self.yellow_role_states

        cmd = make_robot_command()
        vx = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.float32)
        vy = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.float32)
        vw = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.float32)
        kick_speed = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.float32)
        chip_speed = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.float32)
        dribbler_on = jnp.zeros(MAX_ROBOTS_PER_TEAM, dtype=jnp.bool_)

        for i in range(n):
            has_contact = bool(own.has_ball_contact[i])
            output, role_states[i] = dispatch_role(
                role_id=int(roles[i]),
                robot_pos=own.pos[i],
                robot_vel=own.vel[i],
                robot_orient=float(own.orientation[i]),
                ball_pos=sim.ball.pos[:2],
                ball_vel=sim.ball.vel[:2],
                has_contact=has_contact,
                own_goal_pos=own_goal_pos,
                opp_goal_pos=opp_goal_pos,
                assigned_pos=positions[i],
                max_vel=self.cfg.blue_robot.vel_abs_max,
                max_accel=self.cfg.blue_robot.acc_speedup_abs_max,
                max_kick_speed=self.cfg.blue_robot.max_linear_kick_speed,
                goal_width=self.cfg.field.goal_width,
                penalty_depth=self.cfg.field.penalty_depth,
                field_half_len=self.cfg.field.length / 2.0,
                role_state=role_states[i],
            )
            vx = vx.at[i].set(output.vx)
            vy = vy.at[i].set(output.vy)
            vw = vw.at[i].set(output.vw)
            kick_speed = kick_speed.at[i].set(output.kick_speed)
            chip_speed = chip_speed.at[i].set(output.chip_speed)
            dribbler_on = dribbler_on.at[i].set(output.dribbler_on)

        return cmd.replace(
            vx=vx,
            vy=vy,
            vw=vw,
            kick_speed=kick_speed,
            chip_speed=chip_speed,
            dribbler_on=dribbler_on,
        )

    def _restart_from_referee_state(self, sim: SimState, previous: RefereeState, current: RefereeState) -> SimState:
        prev_state = int(previous.game_state)
        next_state = int(current.game_state)
        if next_state == prev_state:
            return sim

        if next_state in {STATE_PREPARE_KICKOFF_BLUE, STATE_PREPARE_KICKOFF_YELLOW}:
            sim = self.apply_formation(sim, "both", "kickoff")
            return self.apply_ball_preset(sim, "center")

        if next_state == STATE_PREPARE_PENALTY_BLUE:
            sim = self.apply_formation(sim, "blue", "penalty_attack")
            sim = self.apply_formation(sim, "yellow", "penalty_defend")
            return self.apply_ball_preset(sim, "penalty_2")

        if next_state == STATE_PREPARE_PENALTY_YELLOW:
            sim = self.apply_formation(sim, "yellow", "penalty_attack")
            sim = self.apply_formation(sim, "blue", "penalty_defend")
            return self.apply_ball_preset(sim, "penalty_1")

        if next_state in {STATE_STOP, STATE_FREE_KICK_BLUE, STATE_FREE_KICK_YELLOW}:
            foul_pos = current.foul_pos
            if int(current.foul_team) == 0:
                preset = "penalty_1" if float(foul_pos[0]) > 0 else "center"
            else:
                preset = "penalty_2" if float(foul_pos[0]) < 0 else "center"
            ball_pos = jnp.array([float(foul_pos[0]), float(foul_pos[1]), self.cfg.ball.radius], dtype=jnp.float32)
            if not jnp.isfinite(ball_pos[:2]).all() or (float(jnp.linalg.norm(ball_pos[:2])) == 0.0 and next_state != STATE_STOP):
                ball_pos = self.ball_preset(preset)
            ball = sim.ball.replace(pos=ball_pos, vel=jnp.zeros(3), ang_vel=jnp.zeros(3))
            sim = sim.replace(ball=ball)
            awarded_team = 0 if next_state == STATE_FREE_KICK_BLUE else 1
            team_pos, team_orient = self._formation_positions(awarded_team, "inside_2")
            sim = self._replace_team(sim, awarded_team, team_pos, team_orient)
            return sim

        if next_state in {STATE_BALL_PLACEMENT_BLUE, STATE_BALL_PLACEMENT_YELLOW}:
            ball_pos = current.foul_pos
            if not jnp.isfinite(ball_pos).all():
                ball_pos = self.ball_preset("center")[:2]
            ball = sim.ball.replace(
                pos=jnp.array([float(ball_pos[0]), float(ball_pos[1]), self.cfg.ball.radius], dtype=jnp.float32),
                vel=jnp.zeros(3),
                ang_vel=jnp.zeros(3),
            )
            return sim.replace(ball=ball)

        return sim

    def _gc_command_to_state(self, command: int, previous_state: int) -> int:
        mapping = {
            0: STATE_HALT,
            1: STATE_STOP,
            2: STATE_RUNNING,
            3: STATE_RUNNING,
            4: STATE_PREPARE_KICKOFF_YELLOW,
            5: STATE_PREPARE_KICKOFF_BLUE,
            6: STATE_PREPARE_PENALTY_YELLOW,
            7: STATE_PREPARE_PENALTY_BLUE,
            8: STATE_FREE_KICK_YELLOW,
            9: STATE_FREE_KICK_BLUE,
            10: STATE_FREE_KICK_YELLOW,
            11: STATE_FREE_KICK_BLUE,
            12: STATE_STOP,
            13: STATE_STOP,
            14: STATE_GOAL_YELLOW,
            15: STATE_GOAL_BLUE,
            16: STATE_BALL_PLACEMENT_YELLOW,
            17: STATE_BALL_PLACEMENT_BLUE,
        }
        return mapping.get(command, previous_state)

    def apply_gc_referee_message(self, sim: SimState, referee_msg) -> SimState:
        """Update authoritative match state from an official SSL_Referee packet."""
        previous_ref = self.ref_state
        command = int(getattr(referee_msg, "command", -1))
        stage = int(getattr(referee_msg, "stage", -1))
        self.gc_command = command
        self.gc_stage = stage

        game_state = self._gc_command_to_state(command, int(previous_ref.game_state))
        goals_blue = int(getattr(getattr(referee_msg, "blue", None), "score", int(previous_ref.goals_blue)))
        goals_yellow = int(getattr(getattr(referee_msg, "yellow", None), "score", int(previous_ref.goals_yellow)))

        awarded_team = -1
        if command in {8, 10, 16}:
            awarded_team = 1
        elif command in {9, 11, 17}:
            awarded_team = 0

        foul_team = -1
        if awarded_team == 0:
            foul_team = 1
        elif awarded_team == 1:
            foul_team = 0

        foul_pos = previous_ref.foul_pos
        if getattr(referee_msg, "designated_position", None) is not None:
            pos = referee_msg.designated_position
            if pos.HasField("x") and pos.HasField("y"):
                foul_pos = jnp.array([float(pos.x) / 1000.0, float(pos.y) / 1000.0], dtype=jnp.float32)

        self.ref_state = previous_ref.replace(
            game_state=jnp.int32(game_state),
            foul_code=jnp.int32(FOUL_NONE),
            foul_team=jnp.int32(foul_team),
            foul_pos=foul_pos,
            goals_blue=jnp.int32(goals_blue),
            goals_yellow=jnp.int32(goals_yellow),
        )
        return self._restart_from_referee_state(sim, previous_ref, self.ref_state)

    def step(
        self,
        sim: SimState,
        step_fn,
        manual_blue_cmd: RobotCommand,
        manual_yellow_cmd: RobotCommand,
    ) -> tuple[SimState, RobotCommand, RobotCommand]:
        """Advance the match by one physics step."""
        if self.control_blue == CONTROL_COACH and int(self.ref_state.game_state) == STATE_RUNNING:
            blue_cmd = self._coach_commands_for_team(sim, 0)
        else:
            blue_cmd = manual_blue_cmd if self.control_blue == CONTROL_MANUAL else make_robot_command()

        if self.control_yellow == CONTROL_COACH and int(self.ref_state.game_state) == STATE_RUNNING:
            yellow_cmd = self._coach_commands_for_team(sim, 1)
        else:
            yellow_cmd = manual_yellow_cmd if self.control_yellow == CONTROL_MANUAL else make_robot_command()

        sim = step_fn(sim, blue_cmd, yellow_cmd)
        if self.active_referee_mode == REFEREE_BUILTIN:
            previous_ref = self.ref_state
            self.ref_state = referee_step(
                sim,
                self.ref_state,
                field_half_len=self.cfg.field.length / 2.0,
                field_half_wid=self.cfg.field.width / 2.0,
                goal_width=self.cfg.field.goal_width,
                goal_depth=self.cfg.field.goal_depth,
                penalty_depth=self.cfg.field.penalty_depth,
                robot_radius=self.cfg.blue_robot.radius,
                max_ball_speed=self.cfg.game.max_ball_speed,
                crash_speed=1.5,
            )
            sim = self._restart_from_referee_state(sim, previous_ref, self.ref_state)
        self.match_time = float(sim.time)
        return sim, blue_cmd, yellow_cmd

    def match_summary(self) -> dict:
        """Return a JSON-safe match summary for the GUI and proof output."""
        return {
            "match_time": self.match_time,
            "score_blue": int(self.ref_state.goals_blue),
            "score_yellow": int(self.ref_state.goals_yellow),
            "control_blue": self.control_blue,
            "control_yellow": self.control_yellow,
            "scenario": self.scenario,
            "available_ball_presets": list(BALL_PRESET_NAMES),
            "available_formations": list(FORMATION_NAMES),
            "referee": {
                "requested_mode": self.requested_referee_mode,
                "active_mode": self.active_referee_mode,
                "game_state": int(self.ref_state.game_state),
                "game_state_name": STATE_NAMES.get(int(self.ref_state.game_state), "UNKNOWN"),
                "foul_code": int(self.ref_state.foul_code),
                "foul_team": int(self.ref_state.foul_team),
                "foul_pos": [
                    float(self.ref_state.foul_pos[0]),
                    float(self.ref_state.foul_pos[1]),
                ],
                "gc_stage": self.gc_stage,
                "gc_stage_name": GC_STAGE_NAMES.get(self.gc_stage, "UNKNOWN") if self.gc_stage >= 0 else None,
                "gc_command": self.gc_command,
                "gc_command_name": GC_COMMAND_NAMES.get(self.gc_command, "UNKNOWN") if self.gc_command >= 0 else None,
            },
        }

    def write_proof_bundle(self, sim: SimState, frame_number: int) -> None:
        """Persist a lightweight proof bundle for WSL/Docker demo runs."""
        proof_path = self.proof_path
        if proof_path is None or frame_number % self.proof_write_every != 0:
            return
        proof_path.mkdir(parents=True, exist_ok=True)
        latest_state = {
            "frame": frame_number,
            "ball": {
                "x": float(sim.ball.pos[0]),
                "y": float(sim.ball.pos[1]),
                "z": float(sim.ball.pos[2]),
            },
            "match": self.match_summary(),
        }
        (proof_path / "match_state.json").write_text(json.dumps(latest_state, indent=2), encoding="utf-8")
        (proof_path / "README.txt").write_text(
            "Proof bundle for grsax realtime demo.\n"
            "Contains latest match state and referee summary.\n"
            "For full visual proof, open the GUI URL from the demo logs in WSL or Docker.\n",
            encoding="utf-8",
        )
