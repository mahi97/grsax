"""Real-time UDP server — drop-in replacement for grSim.

Runs the grsax physics engine in real-time and communicates using
standard SSL-Vision multicast and grSim command protocols, so any
existing SSL software stack can connect without modification.

Architecture:
- Async main loop running at ``cfg.sim.dt`` interval
- Multicast UDP sender for SSL_WrapperPacket (detection + geometry)
- UDP receiver for grSim_Packet (robot commands + replacements)
- Optional WebSocket bridge for the GUI

Usage::

    server = GrsaxServer()
    await server.start()  # or asyncio.run(server.run())
"""

# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportReturnType=false, reportInvalidTypeForm=false
# (protobuf dynamic attributes; chex.dataclass constructors; websockets API; dynamic protobuf classes)

from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import socket
from typing import Any

import jax
import jax.numpy as jnp

from grsax.config import GrsaxConfig, make_config
from grsax.physics.state import (
    MAX_ROBOTS_PER_TEAM,
    RobotCommand,
    SimState,
    make_ball_state,
    make_robot_state,
)
from grsax.physics.engine import make_step_fn
from grsax.proto.messages import (
    SSL_DetectionBall,
    SSL_DetectionFrame,
    SSL_DetectionRobot,
    SSL_GeometryCameraCalibration,
    SSL_GeometryData,
    SSL_GeometryFieldSize,
    SSL_FieldLineSegment,
    SSL_FieldCircularArc,
    SSL_WrapperPacket,
    Vector2f,
    grSim_Packet,
    Robot_Status,
    Robots_Status,
    SSL_Referee,
)
from grsax.realtime.match import (
    CONTROL_MANUAL,
    FORMATION_NAMES,
    MatchRuntime,
    REFEREE_BUILTIN,
    REFEREE_GC,
)

logger = logging.getLogger("grsax.realtime")

DEFAULT_GC_REFEREE_ADDR = "224.5.23.1"
DEFAULT_GC_REFEREE_PORT = 10003


# ── Conversion: SimState → protobuf ─────────────────────────────────────

def _sim_to_detection(
    sim: SimState,
    frame_number: int,
    camera_id: int = 0,
) -> SSL_DetectionFrame:
    """Build an SSL_DetectionFrame from current simulation state."""
    t = float(sim.time)
    frame = SSL_DetectionFrame()
    frame.frame_number = frame_number
    frame.t_capture = t
    frame.t_sent = t
    frame.camera_id = camera_id

    # Ball (mm conversion: SSL-Vision uses mm)
    ball_pos = sim.ball.pos
    b = frame.balls.add()
    b.confidence = 1.0
    b.x = float(ball_pos[0]) * 1000.0
    b.y = float(ball_pos[1]) * 1000.0
    b.z = float(ball_pos[2]) * 1000.0
    b.pixel_x = 0.0
    b.pixel_y = 0.0

    # Blue robots
    for i in range(MAX_ROBOTS_PER_TEAM):
        if not bool(sim.blue.active[i]):
            continue
        r = frame.robots_blue.add()
        r.confidence = 1.0
        r.robot_id = i
        r.x = float(sim.blue.pos[i, 0]) * 1000.0
        r.y = float(sim.blue.pos[i, 1]) * 1000.0
        r.orientation = float(sim.blue.orientation[i])
        r.pixel_x = 0.0
        r.pixel_y = 0.0

    # Yellow robots
    for i in range(MAX_ROBOTS_PER_TEAM):
        if not bool(sim.yellow.active[i]):
            continue
        r = frame.robots_yellow.add()
        r.confidence = 1.0
        r.robot_id = i
        r.x = float(sim.yellow.pos[i, 0]) * 1000.0
        r.y = float(sim.yellow.pos[i, 1]) * 1000.0
        r.orientation = float(sim.yellow.orientation[i])
        r.pixel_x = 0.0
        r.pixel_y = 0.0

    return frame


def _build_geometry(cfg: GrsaxConfig) -> SSL_GeometryData:
    """Build geometry packet from config (sent periodically)."""
    f = cfg.field
    geo = SSL_GeometryData()
    fs = geo.field
    fs.field_length = int(f.length * 1000)
    fs.field_width = int(f.width * 1000)
    fs.goal_width = int(f.goal_width * 1000)
    fs.goal_depth = int(f.goal_depth * 1000)
    fs.boundary_width = int(f.margin * 1000)
    fs.penalty_area_depth = int(f.penalty_depth * 1000)
    fs.penalty_area_width = int(f.penalty_width * 1000)

    # Field lines
    half_l = f.length / 2 * 1000
    half_w = f.width / 2 * 1000
    pen_d = f.penalty_depth * 1000
    pen_w = f.penalty_width / 2 * 1000
    lw = f.line_width * 1000

    def add_line(name: str, x1: float, y1: float, x2: float, y2: float):
        line = fs.field_lines.add()
        line.name = name
        line.p1.x = x1
        line.p1.y = y1
        line.p2.x = x2
        line.p2.y = y2
        line.thickness = lw

    add_line("TopTouchLine", -half_l, half_w, half_l, half_w)
    add_line("BottomTouchLine", -half_l, -half_w, half_l, -half_w)
    add_line("LeftGoalLine", -half_l, -half_w, -half_l, half_w)
    add_line("RightGoalLine", half_l, -half_w, half_l, half_w)
    add_line("HalfwayLine", 0, -half_w, 0, half_w)
    add_line("LeftPenaltyStretch", -half_l + pen_d, -pen_w, -half_l + pen_d, pen_w)
    add_line("RightPenaltyStretch", half_l - pen_d, -pen_w, half_l - pen_d, pen_w)

    # Center circle
    arc = fs.field_arcs.add()
    arc.name = "CenterCircle"
    arc.center.x = 0.0
    arc.center.y = 0.0
    arc.radius = f.center_radius * 1000
    arc.a1 = 0.0
    arc.a2 = 2 * math.pi
    arc.thickness = lw

    return geo


def _build_robot_status(sim: SimState, is_yellow: bool) -> Robots_Status:
    """Build robot status feedback."""
    team = sim.yellow if is_yellow else sim.blue
    status = Robots_Status()
    for i in range(MAX_ROBOTS_PER_TEAM):
        if not bool(team.active[i]):
            continue
        rs = status.robots_status.add()
        rs.robot_id = i
        rs.infrared = bool(team.infrared[i])
        rs.flat_kick = False
        rs.chip_kick = False
    return status


# ── Conversion: protobuf → RobotCommand ─────────────────────────────────

def _empty_command(n: int = MAX_ROBOTS_PER_TEAM) -> RobotCommand:
    return RobotCommand(
        use_wheel_speeds=jnp.zeros(n, dtype=jnp.bool_),
        wheel_speeds=jnp.zeros((n, 4), dtype=jnp.float32),
        vx=jnp.zeros(n, dtype=jnp.float32),
        vy=jnp.zeros(n, dtype=jnp.float32),
        vw=jnp.zeros(n, dtype=jnp.float32),
        use_global_vel=jnp.zeros(n, dtype=jnp.bool_),
        kick_speed=jnp.zeros(n, dtype=jnp.float32),
        chip_speed=jnp.zeros(n, dtype=jnp.float32),
        chip_angle=jnp.full(n, math.pi / 4, dtype=jnp.float32),
        dribbler_on=jnp.zeros(n, dtype=jnp.bool_),
    )


def _apply_grsim_commands(cmd: RobotCommand, pb_commands) -> RobotCommand:
    """Merge grSim_Robot_Command messages into a RobotCommand."""
    # Convert to numpy for mutation, then back to jnp
    use_ws = jnp.array(cmd.use_wheel_speeds)
    ws = jnp.array(cmd.wheel_speeds)
    vx = jnp.array(cmd.vx)
    vy = jnp.array(cmd.vy)
    vw = jnp.array(cmd.vw)
    kick = jnp.array(cmd.kick_speed)
    chip = jnp.array(cmd.chip_speed)
    dribbler = jnp.array(cmd.dribbler_on)

    for rc in pb_commands:
        rid = rc.id
        if rid >= MAX_ROBOTS_PER_TEAM:
            continue

        if rc.wheelsspeed:
            use_ws = use_ws.at[rid].set(True)
            ws = ws.at[rid].set(jnp.array([rc.wheel1, rc.wheel2, rc.wheel3, rc.wheel4]))
        else:
            use_ws = use_ws.at[rid].set(False)
            vx = vx.at[rid].set(rc.veltangent)
            vy = vy.at[rid].set(rc.velnormal)
            vw = vw.at[rid].set(rc.velangular)

        if rc.kickspeedx > 0:
            kick = kick.at[rid].set(rc.kickspeedx)
        if rc.kickspeedz > 0:
            chip = chip.at[rid].set(rc.kickspeedz)

        dribbler = dribbler.at[rid].set(rc.spinner)

    return RobotCommand(
        use_wheel_speeds=use_ws,
        wheel_speeds=ws,
        vx=vx, vy=vy, vw=vw,
        use_global_vel=cmd.use_global_vel,
        kick_speed=kick,
        chip_speed=chip,
        chip_angle=cmd.chip_angle,
        dribbler_on=dribbler,
    )


# ── UDP Protocol ─────────────────────────────────────────────────────────

class _CommandReceiver(asyncio.DatagramProtocol):
    """Receives grSim_Packet commands via UDP."""

    def __init__(self, server: GrsaxServer):
        self._server = server

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            pkt = grSim_Packet()
            pkt.ParseFromString(data)
            self._server._handle_packet(pkt)
        except Exception:
            logger.debug("Failed to parse incoming packet from %s", addr)


class _RefereeReceiver(asyncio.DatagramProtocol):
    """Receives official SSL_Referee packets from the game controller."""

    def __init__(self, server: GrsaxServer):
        self._server = server

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            pkt = SSL_Referee()
            pkt.ParseFromString(data)
            self._server._handle_referee_message(pkt)
        except Exception:
            logger.debug("Failed to parse referee packet from %s", addr)


class _VisionSender:
    """Sends SSL_WrapperPacket via UDP multicast."""

    def __init__(self, transport: asyncio.DatagramTransport, addr: str, port: int):
        self._transport = transport
        self._addr = addr
        self._port = port

    def send(self, packet: SSL_WrapperPacket) -> None:
        data = packet.SerializeToString()
        self._transport.sendto(data, (self._addr, self._port))


class _StatusSender:
    """Sends Robots_Status via UDP."""

    def __init__(self, transport: asyncio.DatagramTransport, port: int):
        self._transport = transport
        self._port = port

    def send(self, status: Robots_Status, addr: str = "127.0.0.1") -> None:
        data = status.SerializeToString()
        self._transport.sendto(data, (addr, self._port))


# ── Main Server ──────────────────────────────────────────────────────────

class GrsaxServer:
    """Real-time simulator server — grSim-compatible.

    Runs the JAX physics engine in a loop at the configured timestep rate,
    and communicates using standard SSL protocols over UDP.

    Parameters
    ----------
    cfg : GrsaxConfig, optional
        Full configuration. Defaults are appropriate for Div-A.
    n_blue : int
        Number of active blue robots.
    n_yellow : int
        Number of active yellow robots.
    """

    def __init__(
        self,
        cfg: GrsaxConfig | None = None,
        n_blue: int = 11,
        n_yellow: int = 11,
        control_blue: str = CONTROL_MANUAL,
        control_yellow: str = CONTROL_MANUAL,
        referee_mode: str = REFEREE_BUILTIN,
        scenario: str | None = None,
        proof_dir: str | None = None,
        gc_referee_addr: str = DEFAULT_GC_REFEREE_ADDR,
        gc_referee_port: int = DEFAULT_GC_REFEREE_PORT,
    ):
        base_cfg = cfg or make_config()
        max_robots = max(n_blue, n_yellow, int(base_cfg.game.robots_per_team))
        if int(base_cfg.game.robots_per_team) != max_robots:
            base_cfg = base_cfg.replace(
                game=base_cfg.game.replace(robots_per_team=max_robots)
            )
        self.cfg = base_cfg
        self.n_blue = n_blue
        self.n_yellow = n_yellow
        self._gc_referee_addr = gc_referee_addr
        self._gc_referee_port = gc_referee_port

        # Physics
        self._step_fn = make_step_fn(self.cfg)
        self._match = MatchRuntime(
            cfg=self.cfg,
            n_blue=n_blue,
            n_yellow=n_yellow,
            control_blue=control_blue,
            control_yellow=control_yellow,
            referee_mode=referee_mode,
            scenario=scenario,
            proof_dir=proof_dir,
        )
        self._sim: SimState = self._match.make_initial_state()
        self.n_blue = self._match.n_blue
        self.n_yellow = self._match.n_yellow
        self._manual_blue_cmd = _empty_command()
        self._manual_yellow_cmd = _empty_command()
        self._blue_cmd = _empty_command()
        self._yellow_cmd = _empty_command()

        # Network state
        self._vision_sender: _VisionSender | None = None
        self._blue_status_sender: _StatusSender | None = None
        self._yellow_status_sender: _StatusSender | None = None
        self._frame_number = 0
        self._geometry = _build_geometry(self.cfg)
        self._geometry_counter = 0

        # WebSocket subscribers (for GUI)
        self._ws_subscribers: set = set()

        # Control
        self._loop_running = False
        self._paused = False

    @property
    def _running(self) -> bool:
        """Compatibility view of server activity used by the existing tests."""
        return self._loop_running and not self._paused

    @_running.setter
    def _running(self, value: bool) -> None:
        self._loop_running = bool(value)
        if not value:
            self._paused = False

    def _handle_packet(self, pkt) -> None:
        """Process incoming grSim_Packet."""
        if pkt.HasField("commands"):
            cmds = pkt.commands
            if cmds.isteamyellow:
                self._manual_yellow_cmd = _apply_grsim_commands(
                    _empty_command(), cmds.robot_commands,
                )
            else:
                self._manual_blue_cmd = _apply_grsim_commands(
                    _empty_command(), cmds.robot_commands,
                )

        if pkt.HasField("replacement"):
            self._handle_replacement(pkt.replacement)

    def _handle_replacement(self, repl) -> None:
        """Apply ball/robot teleportation from grSim replacement packet."""
        sim = self._sim

        if repl.HasField("ball"):
            b = repl.ball
            x = float(b.x) if b.HasField("x") else float(sim.ball.pos[0])
            y = float(b.y) if b.HasField("y") else float(sim.ball.pos[1])
            vx = float(b.vx) if b.HasField("vx") else 0.0
            vy = float(b.vy) if b.HasField("vy") else 0.0
            sim = self._match.teleport_ball(sim, x=x, y=y, z=float(sim.ball.pos[2]), vx=vx, vy=vy)

        for rr in repl.robots:
            team = 1 if rr.yellowteam else 0
            sim = self._match.teleport_robot(sim, team=team, robot_id=rr.id, x=float(rr.x), y=float(rr.y), orientation=float(rr.dir))

        self._sim = sim

    def _handle_referee_message(self, pkt: SSL_Referee) -> None:
        """Apply an authoritative referee update from the official GC."""
        if self._match.active_referee_mode != REFEREE_GC:
            return
        self._sim = self._match.apply_gc_referee_message(self._sim, pkt)

    async def _start_referee_listener(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start UDP intake for official SSL_Referee packets."""
        addr = self._gc_referee_addr
        port = self._gc_referee_port
        if not addr or port <= 0:
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", port))
        except OSError:
            sock.bind((addr, port))

        try:
            if ipaddress.ip_address(addr).is_multicast:
                membership = socket.inet_aton(addr) + socket.inet_aton("0.0.0.0")
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        except ValueError:
            logger.warning("Invalid GC referee address %s; listening without multicast join", addr)

        sock.setblocking(False)
        await loop.create_datagram_endpoint(lambda: _RefereeReceiver(self), sock=sock)

    async def _physics_loop(self) -> None:
        """Main simulation loop running at real-time rate."""
        dt = float(self.cfg.sim.dt)
        loop = asyncio.get_event_loop()

        while self._loop_running:
            t_start = loop.time()

            # Handle pause: keep the loop alive but skip physics
            if self._paused:
                # Still broadcast current state so GUI stays connected
                if self._ws_subscribers:
                    state_json = self._sim_to_json()
                    dead = set()
                    for ws in self._ws_subscribers:
                        try:
                            await ws.send(state_json)
                        except Exception:
                            dead.add(ws)
                    self._ws_subscribers -= dead
                await asyncio.sleep(dt)
                continue

            self._sim, self._blue_cmd, self._yellow_cmd = self._match.step(
                self._sim,
                self._step_fn,
                self._manual_blue_cmd,
                self._manual_yellow_cmd,
            )

            # Build and send detection
            detection = _sim_to_detection(self._sim, self._frame_number)
            self._frame_number += 1

            wrapper = SSL_WrapperPacket()
            wrapper.detection.CopyFrom(detection)

            # Periodically include geometry
            self._geometry_counter += 1
            send_geo_every = self.cfg.comm.send_geometry_every
            if send_geo_every > 0 and self._geometry_counter >= send_geo_every:
                wrapper.geometry.CopyFrom(self._geometry)
                self._geometry_counter = 0

            if self._vision_sender:
                self._vision_sender.send(wrapper)

            # Send robot status
            if self._blue_status_sender:
                self._blue_status_sender.send(
                    _build_robot_status(self._sim, is_yellow=False)
                )
            if self._yellow_status_sender:
                self._yellow_status_sender.send(
                    _build_robot_status(self._sim, is_yellow=True)
                )

            # Broadcast to WebSocket subscribers
            if self._ws_subscribers:
                state_json = self._sim_to_json()
                dead = set()
                for ws in self._ws_subscribers:
                    try:
                        await ws.send(state_json)
                    except Exception:
                        dead.add(ws)
                self._ws_subscribers -= dead

            self._match.write_proof_bundle(self._sim, self._frame_number)

            # Sleep until next tick
            elapsed = loop.time() - t_start
            sleep_time = max(0, dt - elapsed)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
            else:
                # When physics takes longer than the target dt, still yield so
                # the GUI HTTP/WebSocket servers remain responsive on slow hosts.
                await asyncio.sleep(0)

    def _sim_to_json(self) -> str:
        """Convert sim state to compact JSON for WebSocket GUI."""
        import json

        sim = self._sim
        ball = {
            "x": float(sim.ball.pos[0]),
            "y": float(sim.ball.pos[1]),
            "z": float(sim.ball.pos[2]),
            "vx": float(sim.ball.vel[0]),
            "vy": float(sim.ball.vel[1]),
            "vz": float(sim.ball.vel[2]),
        }

        def team_json(team, limit: int):
            robots = []
            for i in range(limit):
                robots.append({
                    "id": i,
                    "x": float(team.pos[i, 0]),
                    "y": float(team.pos[i, 1]),
                    "o": float(team.orientation[i]),
                    "active": bool(team.active[i]),
                    "infrared": bool(team.infrared[i]),
                    "has_ball_contact": bool(team.has_ball_contact[i]),
                })
            return robots

        data = {
            "t": float(sim.time),
            "paused": self._paused,
            "ball": ball,
            "blue": team_json(sim.blue, self.cfg.game.robots_per_team),
            "yellow": team_json(sim.yellow, self.cfg.game.robots_per_team),
        }
        data.update(self._match.match_summary())
        return json.dumps(data, separators=(",", ":"))

    async def start(self) -> None:
        """Start the server — binds ports and begins simulation loop."""
        loop = asyncio.get_event_loop()
        comm = self.cfg.comm

        # Vision multicast sender
        vision_transport, _ = await loop.create_datagram_endpoint(
            asyncio.DatagramProtocol,
            family=socket.AF_INET,
            allow_broadcast=True,
        )
        self._vision_sender = _VisionSender(
            vision_transport, comm.vision_multicast_addr, comm.vision_multicast_port,
        )

        # Robot status senders
        blue_status_transport, _ = await loop.create_datagram_endpoint(
            asyncio.DatagramProtocol,
            family=socket.AF_INET,
            allow_broadcast=True,
        )
        self._blue_status_sender = _StatusSender(blue_status_transport, comm.blue_status_port)

        yellow_status_transport, _ = await loop.create_datagram_endpoint(
            asyncio.DatagramProtocol,
            family=socket.AF_INET,
            allow_broadcast=True,
        )
        self._yellow_status_sender = _StatusSender(yellow_status_transport, comm.yellow_status_port)

        # Command receiver
        await loop.create_datagram_endpoint(
            lambda: _CommandReceiver(self),
            local_addr=("0.0.0.0", comm.command_listen_port),
        )

        if self._match.active_referee_mode == REFEREE_GC:
            await self._start_referee_listener(loop)

        logger.info("grsax server started")
        logger.info("  Vision multicast: %s:%d", comm.vision_multicast_addr, comm.vision_multicast_port)
        logger.info("  Command listen port: %d", comm.command_listen_port)
        logger.info("  Blue status port: %d", comm.blue_status_port)
        logger.info("  Yellow status port: %d", comm.yellow_status_port)
        logger.info("  Simulation dt: %.4f s (%.1f Hz)", float(self.cfg.sim.dt), 1.0 / float(self.cfg.sim.dt))
        logger.info("  Referee mode: %s", self._match.active_referee_mode)
        if self._match.active_referee_mode == REFEREE_GC:
            logger.info("  GC referee listen: %s:%d", self._gc_referee_addr, self._gc_referee_port)

        self._loop_running = True
        await self._physics_loop()

    def stop(self) -> None:
        """Stop the simulation loop."""
        self._loop_running = False
        self._paused = False

    def reset(self, key: jax.Array | None = None) -> None:
        """Reset simulation to initial state."""
        self._sim = self._match.make_initial_state()
        self.n_blue = self._match.n_blue
        self.n_yellow = self._match.n_yellow
        self._manual_blue_cmd = _empty_command()
        self._manual_yellow_cmd = _empty_command()
        self._blue_cmd = _empty_command()
        self._yellow_cmd = _empty_command()

    async def run(self) -> None:
        """Convenience: start server and run until interrupted."""
        try:
            await self.start()
        except asyncio.CancelledError:
            self.stop()

    # ── WebSocket support (optional) ─────────────────────────────────

    async def start_websocket(self, host: str = "0.0.0.0", port: int = 9090) -> None:
        """Start WebSocket server for GUI clients.

        Requires ``websockets`` package (included in gui extras).
        """
        try:
            import websockets
        except ImportError:
            logger.warning("websockets package not installed. GUI bridge disabled.")
            return

        async def handler(websocket, path=None):
            self._ws_subscribers.add(websocket)
            try:
                async for message in websocket:
                    # Handle GUI → server messages (e.g., teleport, reset)
                    self._handle_ws_message(message)
            finally:
                self._ws_subscribers.discard(websocket)

        server = await websockets.serve(handler, host, port)
        logger.info("WebSocket server started on ws://%s:%d", host, port)
        return server

    def _handle_ws_message(self, message: str) -> None:
        """Handle incoming WebSocket messages from GUI."""
        import json
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return

        action = data.get("action")
        if action in {"reset", "reset_match"}:
            self.reset()
        elif action == "teleport_ball":
            self._sim = self._match.teleport_ball(
                self._sim,
                x=float(data.get("x", 0.0)),
                y=float(data.get("y", 0.0)),
                z=data.get("z"),
                vx=float(data.get("vx", 0.0)),
                vy=float(data.get("vy", 0.0)),
                vz=float(data.get("vz", 0.0)),
            )
        elif action == "teleport_robot":
            self._sim = self._match.teleport_robot(
                self._sim,
                team=data.get("team", "blue"),
                robot_id=int(data.get("id", 0)),
                x=float(data.get("x", 0.0)),
                y=float(data.get("y", 0.0)),
                orientation=data.get("orientation"),
            )
        elif action == "toggle_robot_active":
            self._sim = self._match.toggle_robot_active(
                self._sim,
                team=data.get("team", "blue"),
                robot_id=int(data.get("id", 0)),
            )
        elif action == "apply_formation":
            formation = data.get("formation", "kickoff")
            if formation in FORMATION_NAMES:
                self._sim = self._match.apply_formation(
                    self._sim,
                    target=data.get("target", data.get("team", "both")),
                    formation=formation,
                )
        elif action == "set_ball_preset":
            self._sim = self._match.apply_ball_preset(
                self._sim,
                preset=data.get("preset", "center"),
            )
        elif action == "reset_robot":
            self._sim = self._match.reset_robot(
                self._sim,
                team=data.get("team", "blue"),
                robot_id=int(data.get("id", 0)),
            )
        elif action == "pause":
            self._paused = True
        elif action == "resume":
            self._paused = False


# ── CLI entry point ──────────────────────────────────────────────────────

def main() -> None:
    """CLI entry point for grsax-server."""
    import argparse

    parser = argparse.ArgumentParser(description="grsax — JAX-accelerated SSL simulator")
    parser.add_argument("--blue", type=int, default=11, help="Number of blue robots")
    parser.add_argument("--yellow", type=int, default=11, help="Number of yellow robots")
    parser.add_argument("--control-blue", choices=["manual", "coach"], default="manual", help="Blue team control mode")
    parser.add_argument("--control-yellow", choices=["manual", "coach"], default="manual", help="Yellow team control mode")
    parser.add_argument("--referee-mode", choices=["builtin", "gc"], default="builtin", help="Referee authority mode")
    parser.add_argument("--scenario", type=str, default=None, help="Optional startup scenario name")
    parser.add_argument("--proof-dir", type=str, default=None, help="Optional directory for proof output")
    parser.add_argument("--gc-referee-addr", type=str, default=DEFAULT_GC_REFEREE_ADDR, help="Official GC referee multicast/unicast address")
    parser.add_argument("--gc-referee-port", type=int, default=DEFAULT_GC_REFEREE_PORT, help="Official GC referee UDP port")
    parser.add_argument("--division", choices=["A", "B"], default="A", help="Division")
    parser.add_argument("--vision-port", type=int, default=10020, help="SSL-Vision multicast port")
    parser.add_argument("--command-port", type=int, default=20011, help="Command listen port")
    parser.add_argument("--ws-port", type=int, default=9090, help="WebSocket port for GUI")
    parser.add_argument("--no-ws", action="store_true", help="Disable WebSocket server")
    parser.add_argument("--dt", type=float, default=None, help="Simulation timestep (s)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    from grsax.config import DIV_B_FIELD, CommConfig, SimConfig

    overrides: dict[str, Any] = {}
    if args.division == "B":
        overrides["field"] = DIV_B_FIELD
    comm_kw: dict[str, Any] = {}
    if args.vision_port != 10020:
        comm_kw["vision_multicast_port"] = args.vision_port
    if args.command_port != 20011:
        comm_kw["command_listen_port"] = args.command_port
    if comm_kw:
        overrides["comm"] = CommConfig(**comm_kw)
    if args.dt is not None:
        overrides["sim"] = SimConfig(dt=args.dt)

    cfg = make_config(**overrides)
    server = GrsaxServer(
        cfg=cfg,
        n_blue=args.blue,
        n_yellow=args.yellow,
        control_blue=args.control_blue,
        control_yellow=args.control_yellow,
        referee_mode=args.referee_mode,
        scenario=args.scenario,
        proof_dir=args.proof_dir,
        gc_referee_addr=args.gc_referee_addr,
        gc_referee_port=args.gc_referee_port,
    )

    async def _run():
        if not args.no_ws:
            await server.start_websocket(port=args.ws_port)
        await server.run()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
