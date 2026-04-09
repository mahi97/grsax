"""Pure-Python protobuf message builders for SSL protocols.

Instead of compiling .proto files, we construct and parse protobuf
wire-format messages manually using the ``google.protobuf`` runtime.
This avoids any build-time dependency on ``protoc``.

Supports:
- SSL-Vision detection/geometry packets (output)
- grSim legacy command packets (input)
- SSL Simulation robot control protocol (input)
- grSim replacement / teleport commands (input)
- Robot status feedback (output)
"""

from __future__ import annotations

from google.protobuf import descriptor_pb2 as _dpb
from google.protobuf import descriptor as _d
from google.protobuf import descriptor_pool as _pool
from google.protobuf import message_factory as _factory
from google.protobuf import symbol_database as _sdb

# We build all message types from FileDescriptorProto so they
# inter-operate with any standard protobuf tooling.

_POOL = _pool.DescriptorPool()


# ── helpers ──────────────────────────────────────────────────────────────

def _add_field(msg_proto, name, number, type_, label=_dpb.FieldDescriptorProto.LABEL_OPTIONAL,
               type_name=None, default_value=None):
    f = msg_proto.field.add()
    f.name = name
    f.number = number
    f.type = type_
    f.label = label
    if type_name:
        f.type_name = type_name
    if default_value is not None:
        f.default_value = str(default_value)
    return f


_FLOAT = _dpb.FieldDescriptorProto.TYPE_FLOAT
_DOUBLE = _dpb.FieldDescriptorProto.TYPE_DOUBLE
_UINT32 = _dpb.FieldDescriptorProto.TYPE_UINT32
_UINT64 = _dpb.FieldDescriptorProto.TYPE_UINT64
_INT32 = _dpb.FieldDescriptorProto.TYPE_INT32
_BOOL = _dpb.FieldDescriptorProto.TYPE_BOOL
_STRING = _dpb.FieldDescriptorProto.TYPE_STRING
_MSG = _dpb.FieldDescriptorProto.TYPE_MESSAGE

_OPT = _dpb.FieldDescriptorProto.LABEL_OPTIONAL
_REQ = _dpb.FieldDescriptorProto.LABEL_REQUIRED
_REP = _dpb.FieldDescriptorProto.LABEL_REPEATED


# ── SSL Vision Detection ──────────────────────────────────────────────

def _build_ssl_vision_detection() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "ssl_vision_detection.proto"
    fd.syntax = "proto2"

    # SSL_DetectionBall
    m = fd.message_type.add()
    m.name = "SSL_DetectionBall"
    _add_field(m, "confidence", 1, _FLOAT, _REQ)
    _add_field(m, "area", 2, _UINT32, _OPT)
    _add_field(m, "x", 3, _FLOAT, _REQ)
    _add_field(m, "y", 4, _FLOAT, _REQ)
    _add_field(m, "z", 5, _FLOAT, _OPT)
    _add_field(m, "pixel_x", 6, _FLOAT, _REQ)
    _add_field(m, "pixel_y", 7, _FLOAT, _REQ)

    # SSL_DetectionRobot
    m = fd.message_type.add()
    m.name = "SSL_DetectionRobot"
    _add_field(m, "confidence", 1, _FLOAT, _REQ)
    _add_field(m, "robot_id", 2, _UINT32, _OPT)
    _add_field(m, "x", 3, _FLOAT, _REQ)
    _add_field(m, "y", 4, _FLOAT, _REQ)
    _add_field(m, "orientation", 5, _FLOAT, _OPT)
    _add_field(m, "pixel_x", 6, _FLOAT, _REQ)
    _add_field(m, "pixel_y", 7, _FLOAT, _REQ)
    _add_field(m, "height", 8, _FLOAT, _OPT)

    # SSL_DetectionFrame
    m = fd.message_type.add()
    m.name = "SSL_DetectionFrame"
    _add_field(m, "frame_number", 1, _UINT32, _REQ)
    _add_field(m, "t_capture", 2, _DOUBLE, _REQ)
    _add_field(m, "t_sent", 3, _DOUBLE, _REQ)
    _add_field(m, "camera_id", 4, _UINT32, _REQ)
    _add_field(m, "balls", 5, _MSG, _REP, type_name=".SSL_DetectionBall")
    _add_field(m, "robots_yellow", 6, _MSG, _REP, type_name=".SSL_DetectionRobot")
    _add_field(m, "robots_blue", 7, _MSG, _REP, type_name=".SSL_DetectionRobot")

    return fd


# ── SSL Vision Geometry ────────────────────────────────────────────────

def _build_ssl_vision_geometry() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "ssl_vision_geometry.proto"
    fd.syntax = "proto2"

    # Vector2f
    m = fd.message_type.add()
    m.name = "Vector2f"
    _add_field(m, "x", 1, _FLOAT, _REQ)
    _add_field(m, "y", 2, _FLOAT, _REQ)

    # SSL_FieldLineSegment
    m = fd.message_type.add()
    m.name = "SSL_FieldLineSegment"
    _add_field(m, "name", 1, _STRING, _REQ)
    _add_field(m, "p1", 2, _MSG, _REQ, type_name=".Vector2f")
    _add_field(m, "p2", 3, _MSG, _REQ, type_name=".Vector2f")
    _add_field(m, "thickness", 4, _FLOAT, _REQ)

    # SSL_FieldCircularArc
    m = fd.message_type.add()
    m.name = "SSL_FieldCircularArc"
    _add_field(m, "center", 1, _MSG, _REQ, type_name=".Vector2f")
    _add_field(m, "radius", 2, _FLOAT, _REQ)
    _add_field(m, "a1", 3, _FLOAT, _REQ)
    _add_field(m, "a2", 4, _FLOAT, _REQ)
    _add_field(m, "thickness", 5, _FLOAT, _REQ)
    _add_field(m, "name", 6, _STRING, _REQ)

    # SSL_GeometryFieldSize
    m = fd.message_type.add()
    m.name = "SSL_GeometryFieldSize"
    _add_field(m, "field_length", 1, _INT32, _REQ)
    _add_field(m, "field_width", 2, _INT32, _REQ)
    _add_field(m, "goal_width", 3, _INT32, _REQ)
    _add_field(m, "goal_depth", 4, _INT32, _REQ)
    _add_field(m, "boundary_width", 5, _INT32, _REQ)
    _add_field(m, "field_lines", 6, _MSG, _REP, type_name=".SSL_FieldLineSegment")
    _add_field(m, "field_arcs", 7, _MSG, _REP, type_name=".SSL_FieldCircularArc")
    _add_field(m, "penalty_area_depth", 8, _INT32, _OPT)
    _add_field(m, "penalty_area_width", 9, _INT32, _OPT)

    # SSL_GeometryCameraCalibration
    m = fd.message_type.add()
    m.name = "SSL_GeometryCameraCalibration"
    _add_field(m, "camera_id", 1, _UINT32, _REQ)
    _add_field(m, "focal_length", 2, _FLOAT, _REQ)
    _add_field(m, "principal_point_x", 3, _FLOAT, _REQ)
    _add_field(m, "principal_point_y", 4, _FLOAT, _REQ)
    _add_field(m, "distortion", 5, _FLOAT, _REQ)
    _add_field(m, "q0", 6, _FLOAT, _REQ)
    _add_field(m, "q1", 7, _FLOAT, _REQ)
    _add_field(m, "q2", 8, _FLOAT, _REQ)
    _add_field(m, "q3", 9, _FLOAT, _REQ)
    _add_field(m, "tx", 10, _FLOAT, _REQ)
    _add_field(m, "ty", 11, _FLOAT, _REQ)
    _add_field(m, "tz", 12, _FLOAT, _REQ)

    # SSL_GeometryData
    m = fd.message_type.add()
    m.name = "SSL_GeometryData"
    _add_field(m, "field", 1, _MSG, _REQ, type_name=".SSL_GeometryFieldSize")
    _add_field(m, "calib", 2, _MSG, _REP, type_name=".SSL_GeometryCameraCalibration")

    return fd


# ── SSL Vision Wrapper ──────────────────────────────────────────────────

def _build_ssl_vision_wrapper() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "ssl_vision_wrapper.proto"
    fd.syntax = "proto2"
    fd.dependency.append("ssl_vision_detection.proto")
    fd.dependency.append("ssl_vision_geometry.proto")

    m = fd.message_type.add()
    m.name = "SSL_WrapperPacket"
    _add_field(m, "detection", 1, _MSG, _OPT, type_name=".SSL_DetectionFrame")
    _add_field(m, "geometry", 2, _MSG, _OPT, type_name=".SSL_GeometryData")
    return fd


# ── grSim Commands ───────────────────────────────────────────────────────

def _build_grsim_commands() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "grSim_Commands.proto"
    fd.syntax = "proto2"

    m = fd.message_type.add()
    m.name = "grSim_Robot_Command"
    _add_field(m, "id", 1, _UINT32, _REQ)
    _add_field(m, "kickspeedx", 2, _FLOAT, _REQ)
    _add_field(m, "kickspeedz", 3, _FLOAT, _REQ)
    _add_field(m, "veltangent", 4, _FLOAT, _REQ)
    _add_field(m, "velnormal", 5, _FLOAT, _REQ)
    _add_field(m, "velangular", 6, _FLOAT, _REQ)
    _add_field(m, "spinner", 7, _BOOL, _REQ)
    _add_field(m, "wheelsspeed", 8, _BOOL, _REQ)
    _add_field(m, "wheel1", 9, _FLOAT, _OPT)
    _add_field(m, "wheel2", 10, _FLOAT, _OPT)
    _add_field(m, "wheel3", 11, _FLOAT, _OPT)
    _add_field(m, "wheel4", 12, _FLOAT, _OPT)

    m = fd.message_type.add()
    m.name = "grSim_Commands"
    _add_field(m, "timestamp", 1, _DOUBLE, _REQ)
    _add_field(m, "isteamyellow", 2, _BOOL, _REQ)
    _add_field(m, "robot_commands", 3, _MSG, _REP, type_name=".grSim_Robot_Command")
    return fd


# ── grSim Replacement ────────────────────────────────────────────────────

def _build_grsim_replacement() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "grSim_Replacement.proto"
    fd.syntax = "proto2"

    m = fd.message_type.add()
    m.name = "grSim_RobotReplacement"
    _add_field(m, "x", 1, _DOUBLE, _REQ)
    _add_field(m, "y", 2, _DOUBLE, _REQ)
    _add_field(m, "dir", 3, _DOUBLE, _REQ)
    _add_field(m, "id", 4, _UINT32, _REQ)
    _add_field(m, "yellowteam", 5, _BOOL, _REQ)
    _add_field(m, "turnon", 6, _BOOL, _OPT)

    m = fd.message_type.add()
    m.name = "grSim_BallReplacement"
    _add_field(m, "x", 1, _DOUBLE, _OPT)
    _add_field(m, "y", 2, _DOUBLE, _OPT)
    _add_field(m, "vx", 3, _DOUBLE, _OPT)
    _add_field(m, "vy", 4, _DOUBLE, _OPT)

    m = fd.message_type.add()
    m.name = "grSim_Replacement"
    _add_field(m, "ball", 1, _MSG, _OPT, type_name=".grSim_BallReplacement")
    _add_field(m, "robots", 2, _MSG, _REP, type_name=".grSim_RobotReplacement")
    return fd


# ── grSim Packet ──────────────────────────────────────────────────────────

def _build_grsim_packet() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "grSim_Packet.proto"
    fd.syntax = "proto2"
    fd.dependency.append("grSim_Commands.proto")
    fd.dependency.append("grSim_Replacement.proto")

    m = fd.message_type.add()
    m.name = "grSim_Packet"
    _add_field(m, "commands", 1, _MSG, _OPT, type_name=".grSim_Commands")
    _add_field(m, "replacement", 2, _MSG, _OPT, type_name=".grSim_Replacement")
    return fd


# ── grSim Robot Status ────────────────────────────────────────────────────

def _build_grsim_robotstatus() -> _dpb.FileDescriptorProto:
    fd = _dpb.FileDescriptorProto()
    fd.name = "grSim_Robotstatus.proto"
    fd.syntax = "proto2"

    m = fd.message_type.add()
    m.name = "Robot_Status"
    _add_field(m, "robot_id", 1, _INT32, _REQ)
    _add_field(m, "infrared", 2, _BOOL, _REQ)
    _add_field(m, "flat_kick", 3, _BOOL, _REQ)
    _add_field(m, "chip_kick", 4, _BOOL, _REQ)

    m = fd.message_type.add()
    m.name = "Robots_Status"
    _add_field(m, "robots_status", 1, _MSG, _REP, type_name=".Robot_Status")
    return fd


# ── SSL Referee (official game controller output) ──────────────────────

def _build_ssl_referee() -> _dpb.FileDescriptorProto:
    """Build the standard SSL_Referee packet used by the official GC."""
    fd = _dpb.FileDescriptorProto()
    fd.name = "referee.proto"
    fd.syntax = "proto2"

    team = fd.message_type.add()
    team.name = "SSL_Referee_TeamInfo"
    _add_field(team, "name", 1, _STRING, _REQ)
    _add_field(team, "score", 2, _UINT32, _REQ)
    _add_field(team, "red_cards", 3, _UINT32, _REQ)
    _add_field(team, "yellow_card_times", 4, _UINT32, _REP)
    _add_field(team, "yellow_cards", 5, _UINT32, _REQ)
    _add_field(team, "timeouts", 6, _UINT32, _REQ)
    _add_field(team, "timeout_time", 7, _UINT32, _REQ)
    _add_field(team, "goalie", 8, _UINT32, _REQ)

    point = fd.message_type.add()
    point.name = "SSL_Referee_Point"
    _add_field(point, "x", 1, _FLOAT, _REQ)
    _add_field(point, "y", 2, _FLOAT, _REQ)

    msg = fd.message_type.add()
    msg.name = "SSL_Referee"
    _add_field(msg, "packet_timestamp", 1, _UINT64, _REQ)
    _add_field(msg, "stage", 2, _INT32, _REQ)
    _add_field(msg, "stage_time_left", 3, _INT32, _OPT)
    _add_field(msg, "command", 4, _INT32, _REQ)
    _add_field(msg, "command_counter", 5, _UINT32, _REQ)
    _add_field(msg, "command_timestamp", 6, _UINT64, _REQ)
    _add_field(msg, "yellow", 7, _MSG, _REQ, type_name=".SSL_Referee_TeamInfo")
    _add_field(msg, "blue", 8, _MSG, _REQ, type_name=".SSL_Referee_TeamInfo")
    _add_field(msg, "designated_position", 9, _MSG, _OPT, type_name=".SSL_Referee_Point")
    return fd


# ── Register all descriptors and create message classes ────────────────

_FILE_BUILDERS = [
    _build_ssl_vision_detection,
    _build_ssl_vision_geometry,
    _build_ssl_vision_wrapper,
    _build_grsim_commands,
    _build_grsim_replacement,
    _build_grsim_packet,
    _build_grsim_robotstatus,
    _build_ssl_referee,
]

for _builder in _FILE_BUILDERS:
    _fd = _builder()
    _POOL.Add(_fd)


def _get_cls(name: str):
    desc = _POOL.FindMessageTypeByName(name)
    return _factory.GetMessageClass(desc)


# ── Public message classes ────────────────────────────────────────────

SSL_DetectionBall = _get_cls("SSL_DetectionBall")
SSL_DetectionRobot = _get_cls("SSL_DetectionRobot")
SSL_DetectionFrame = _get_cls("SSL_DetectionFrame")
SSL_GeometryFieldSize = _get_cls("SSL_GeometryFieldSize")
SSL_GeometryCameraCalibration = _get_cls("SSL_GeometryCameraCalibration")
SSL_GeometryData = _get_cls("SSL_GeometryData")
SSL_WrapperPacket = _get_cls("SSL_WrapperPacket")
SSL_FieldLineSegment = _get_cls("SSL_FieldLineSegment")
SSL_FieldCircularArc = _get_cls("SSL_FieldCircularArc")
Vector2f = _get_cls("Vector2f")

grSim_Robot_Command = _get_cls("grSim_Robot_Command")
grSim_Commands = _get_cls("grSim_Commands")
grSim_RobotReplacement = _get_cls("grSim_RobotReplacement")
grSim_BallReplacement = _get_cls("grSim_BallReplacement")
grSim_Replacement = _get_cls("grSim_Replacement")
grSim_Packet = _get_cls("grSim_Packet")
Robot_Status = _get_cls("Robot_Status")
Robots_Status = _get_cls("Robots_Status")
SSL_Referee = _get_cls("SSL_Referee")
SSL_Referee_TeamInfo = _get_cls("SSL_Referee_TeamInfo")
SSL_Referee_Point = _get_cls("SSL_Referee_Point")
