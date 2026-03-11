# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-12-01

### Added

- **Physics engine** (`physics/engine.py`): 4-wheel omnidirectional kinematics, rigid-body
  collisions (robot-robot, robot-ball, wall), flat and chip kicks, dribbler force, sub-stepping.
- **State types** (`physics/state.py`): JAX pytree dataclasses — `SimState`, `BallState`,
  `RobotState`, `RobotCommand`.
- **World management** (`physics/world.py`): `create_world`, `reset_world`, `teleport_ball`,
  `teleport_robot`, formation presets.
- **Configuration** (`config.py`): Frozen dataclasses for field, robot, ball, simulation,
  noise, domain randomization. Division A/B presets.
- **RL environments** (`envs/`):
  - `WheelEnv` — direct wheel velocity control (level 0)
  - `VelocityEnv` — robot-frame velocity control (level 1)
  - `MultiAgentEnv` — ego-centric per-robot observations (level 1.5)
  - `SelfPlayEnv` — controls both teams (level 2)
  - `SkillEnv` — skill selection with parameters (level 2.1)
  - `CoachEnv` — strategic role assignment (level 4)
- **Skills** (`skills/core.py`): 7 skills — `goto_point`, `kick_to_point`, `chip_to_point`,
  `receive_ball`, `one_touch_kick`, `dribble_to_point`, `mark_opponent`.
- **Navigation** (`skills/navigation.py`): Bang-bang trajectory planning with acceleration limits.
- **Roles** (`roles/core.py`): 4 state-machine roles — `goalkeeper`, `attacker`, `defender`,
  `support`. Role dispatch via `dispatch_role`.
- **Coach** (`coach/core.py`): Play selection (10 plays), role assignment with Hungarian
  algorithm optimization, `coach_step` function.
- **Automated referee** (`autoref/referee.py`): 13 game states, 10 foul types, goal detection,
  ball-out-of-bounds, crash detection, game state machine.
- **Training — PPO** (`training/ppo.py`): Proximal Policy Optimization with GAE, clipping,
  entropy bonus, learning rate annealing. Fully JIT-compiled.
- **Training — SAC** (`training/sac.py`): Soft Actor-Critic with twin Q-networks, automatic
  entropy tuning, replay buffer. Off-policy training loop.
- **Neural networks** (`training/networks.py`): Flax-based `Actor`, `Critic`, `DoubleCritic`.
- **Protobuf** (`proto/messages.py`): Pure-Python SSL-Vision and grSim protocol buffer
  definitions — no generated code needed.
- **Real-time server** (`realtime/server.py`): Async UDP server compatible with SSL-Vision
  clients and grSim command protocol. WebSocket bridge for GUI.
- **CLI** (`realtime/cli.py`): `grsax-server` command-line entry point.
- **GUI** (`gui/app.py`): Three.js 3D web visualization with WebSocket live updates.
- **Geometry utilities** (`utils/geom.py`): Distance, angle normalization, segment intersection,
  point-in-polygon, circle-line intersection.
- **Math utilities** (`utils/math.py`): Hungarian algorithm, PID controller, bang-bang control.
- **20 training scenarios** (`scenarios/registry.py`): From `empty_field` to `full_11v11`.
- **5 example scripts** (`examples/`): quickstart, PPO training, SAC training, full game with
  coach/roles/referee, scenario exploration.
- **Test suite**: 33+ unit tests covering physics, environments, scenarios, training networks,
  protobuf round-trips, and vmap compatibility.
