# grsax — GPU-Accelerated RoboCup SSL Simulator in Pure JAX

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A pure-JAX reimplementation of [grSim](https://github.com/RoboCup-SSL/grSim) designed for
massively parallel reinforcement learning. Every component — physics, environments, skills,
training — runs through `jax.jit`, `jax.vmap`, and `jax.pmap` for GPU/TPU acceleration.

## Key Features

- **Pure JAX physics engine** — 956-line analytical rigid-body dynamics with sub-stepping, no external C/C++ bindings
- **Vectorized environments** — Run thousands of parallel matches with `vmap`
- **Hierarchical RL APIs** — 6 environment levels from wheel control to coach decisions
- **7 built-in skills** — goto, kick, chip, receive, one-touch, dribble, mark
- **4 tactical roles** — goalkeeper, attacker, defender, support with state machines
- **Automated coach** — Play selection and role assignment
- **Automated referee** — Goal detection, fouls, ball-out, game state machine
- **Built-in training** — PPO and SAC implementations in pure JAX
- **grSim-compatible** — Drop-in real-time protobuf server for existing SSL toolchains
- **Web GUI** — Three.js 3D visualization with live WebSocket updates
- **20 training scenarios** — From 1v1 drills to full 11v11 matches

## Installation

```bash
# Core (JAX + environments + training)
pip install -e .

# With real-time server (protobuf, websockets)
pip install -e ".[realtime]"

# With GUI (aiohttp)
pip install -e ".[gui]"

# Everything
pip install -e ".[all]"

# Development
pip install -e ".[dev]"
```

### Recommended Environments

- **Primary runtime**: WSL + `conda` env `grsax` for real JAX execution and GPU work
- **Docker runtime**: NVIDIA-enabled Docker for reproducible demo and benchmark runs
- **Windows**: editing and smoke tests only; do not treat native Windows runs as the final validation path

Create the WSL environment with:

```bash
conda env create -f environment.yml || conda env update -f environment.yml
conda activate grsax
```

### Related Repositories (Submodules)

This project includes four related SSL repositories as git submodules:

| Submodule | Description | Source |
|-----------|-------------|--------|
| `grSim` | Original C++ RoboCup SSL simulator | [RoboCup-SSL/grSim](https://github.com/RoboCup-SSL/grSim) |
| `ssl` | Parsian SSL AI framework | [ParsianRoboticLab/ssl](https://github.com/ParsianRoboticLab/ssl) |
| `legacy-ssl` | Legacy Parsian SSL codebase | [ParsianRoboticLab/legacy-ssl](https://github.com/ParsianRoboticLab/legacy-ssl) |
| `ssl-game-controller` | Official SSL game controller | [RoboCup-SSL/ssl-game-controller](https://github.com/RoboCup-SSL/ssl-game-controller) |

```bash
# Clone with all submodules
git clone --recurse-submodules git@github.com:mahi97/grsax.git

# Or, if already cloned, pull submodules
git submodule update --init --recursive
```

## Quick Start

### As an RL Environment

```python
import jax
import grsax

# Create a velocity-controlled environment
env = grsax.VelocityEnv()
params = env.default_params()
key = jax.random.PRNGKey(0)

# Reset
obs, state = env.reset(key, params)
print(f"Obs: {obs.shape}, Action: {env.action_size}")

# Step with actions: (N * 4) dims [vx, vy, vw, kick] per robot
action = jax.random.normal(key, (env.action_size,))
obs, state, reward, done, info = env.step(key, state, action, params)
```

### Parallelized Training with PPO

```python
from grsax.envs.centralized import VelocityEnv
from grsax.training.ppo import make_ppo_train, PPOConfig

env = VelocityEnv()
config = PPOConfig(n_envs=64, total_timesteps=1_000_000)
train_fn = make_ppo_train(env, config)

# Fully JIT-compiled — single call trains the entire agent
result = train_fn(jax.random.PRNGKey(0))
print(f"Final reward: {result['metrics']['mean_reward'][-1]}")
```

### Off-Policy Training with SAC

```python
from grsax.training.sac import make_sac_train, SACConfig, add_to_buffer

env = VelocityEnv()
init_fn, update_fn, select_action_fn = make_sac_train(env, SACConfig())
sac_state = init_fn(jax.random.PRNGKey(0))

# Training loop with environment interaction
sac_state, action = select_action_fn(sac_state, obs, deterministic=False)
# ... env.step, add_to_buffer, update_fn ...
```

### Physics Simulation

```python
import jax.numpy as jnp
from grsax.config import make_config
from grsax.physics.world import create_world, reset_world, teleport_ball
from grsax.physics.engine import make_step_fn
from grsax.physics.state import make_robot_command

cfg = make_config()
sim, cfg = create_world(cfg)
sim = reset_world(cfg, jax.random.PRNGKey(0))
sim = teleport_ball(sim, jnp.array([0., 0., 0.]), jnp.array([2., 1., 0.]))

step_fn = make_step_fn(cfg)
blue_cmd = make_robot_command(16)
yellow_cmd = make_robot_command(16)
sim = step_fn(sim, blue_cmd, yellow_cmd)  # one physics step
```

### With Scenarios

```python
from grsax.config import make_config
from grsax.scenarios.registry import get_scenario, apply_scenario, list_scenarios

cfg = make_config()
print(list_scenarios())  # 20 built-in scenarios

setup = get_scenario("shoot_on_goal", cfg)
sim = apply_scenario(cfg, setup)
```

### Skills and Roles

```python
from grsax.skills.core import kick_to_point, make_skill_state
from grsax.roles.core import goalkeeper, make_role_state

# Use a skill directly
skill_state = make_skill_state()
output, skill_state = kick_to_point(
    robot_pos, robot_vel, robot_orient,
    ball_pos, ball_vel, target_pos,
    max_vel=3.0, max_accel=5.0, max_kick_speed=8.0,
    has_contact=True, skill_state=skill_state,
)

# Or use a role (orchestrates skills)
role_state = make_role_state(role_id=0)
output, role_state = goalkeeper(
    robot_pos, robot_vel, robot_orient,
    ball_pos, ball_vel, goal_pos,
    goal_width=1.8, penalty_depth=1.8,
    has_contact=False, max_vel=3.0, max_accel=5.0,
    field_half_len=6.0, role_state=role_state,
)
```

### Coach (Play Selection + Role Assignment)

```python
from grsax.coach.core import make_coach_state, coach_step

coach_state = make_coach_state(n_robots=11)
roles, positions, coach_state = coach_step(
    ball_pos, ball_vel, own_pos, opp_pos,
    own_goal_pos, opp_goal_pos, game_state=2,
    n_robots=11, field_half_len=6.0, field_half_wid=4.5,
    coach_state=coach_state,
)
```

### As a grSim Replacement (Real-Time Server)

```bash
# Start the server (compatible with SSL-Vision clients)
grsax-server --blue 11 --yellow 11 --division A

# With WebSocket GUI
grsax-server --ws-port 9090
# Open browser to view the Three.js 3D visualization
```

### Native Self-Play Match + GUI

The primary demo path is a full autonomous match with the built-in referee,
live web GUI, score HUD, operator controls, and proof bundle output.

```bash
python run_gui.py \
  --control-blue coach \
  --control-yellow coach \
  --referee-mode builtin \
  --scenario full_11v11 \
  --proof-dir proof/native-demo
```

Open `http://localhost:8080`.

The GUI supports:

- live score and referee HUD
- camera presets and follow/lock modes
- ball presets and click-to-place ball control
- robot selection, teleport, reset, and active/inactive toggling
- team formation application from the operator panel

### Official SSL Game Controller Integration

`grsax` can also consume the official `SSL_Referee` feed from
`ssl-game-controller` instead of using the built-in referee state machine.
By default it listens on `224.5.23.1:10003`.

```bash
python run_gui.py \
  --control-blue coach \
  --control-yellow coach \
  --referee-mode gc \
  --gc-referee-addr 224.5.23.1 \
  --gc-referee-port 10003 \
  --scenario full_11v11 \
  --proof-dir proof/gc-demo
```

Docker profile for the staged GC demo:

```bash
docker compose --profile gc up --build grsax-gc ssl-game-controller
```

This profile is intended for Linux/WSL Docker because it uses host networking
so `grsax` can receive the standard multicast referee feed directly.

### Important CLI Flags

- `--control-blue manual|coach`
- `--control-yellow manual|coach`
- `--referee-mode builtin|gc`
- `--scenario <name>`
- `--proof-dir <path>`
- `--gc-referee-addr <host>`
- `--gc-referee-port <port>`

## Architecture

```
grsax/                          ~5,000 lines of pure JAX
├── config.py                   # All parameters (field, robot, ball, sim, network)
├── physics/
│   ├── state.py                # JAX pytree types: BallState, RobotState, SimState
│   ├── engine.py               # Physics: dynamics, collisions, kicks, sub-stepping
│   └── world.py                # World creation, reset, teleport, formations
├── envs/
│   ├── base.py                 # Gymnax-style base environment
│   ├── centralized.py          # WheelEnv, VelocityEnv, SelfPlayEnv
│   ├── multi_agent.py          # MultiAgentEnv (ego-centric per-robot obs)
│   └── high_level.py           # SkillEnv, CoachEnv
├── skills/
│   ├── navigation.py           # Bang-bang trajectory planning
│   └── core.py                 # 7 skills: goto, kick, chip, receive, dribble, ...
├── roles/
│   └── core.py                 # 4 roles: goalkeeper, attacker, defender, support
├── coach/
│   └── core.py                 # 10 plays, role assignment, play selection
├── autoref/
│   └── referee.py              # 13 game states, 10 foul types, full state machine
├── scenarios/
│   └── registry.py             # 20 built-in training scenarios
├── training/
│   ├── networks.py             # Flax: Actor, Critic, DoubleCritic
│   ├── ppo.py                  # PPO with GAE, clipping, entropy bonus
│   └── sac.py                  # SAC with twin-Q, auto-alpha, replay buffer
├── utils/
│   ├── geom.py                 # 2D geometry: lines, circles, polygons
│   └── math.py                 # Hungarian algorithm, PID, bang-bang
├── proto/
│   └── messages.py             # Pure-Python protobuf (SSL-Vision + grSim + SSL_Referee)
├── realtime/
│   ├── server.py               # Async UDP server + WebSocket bridge
│   └── cli.py                  # CLI entry point
└── gui/
    └── app.py                  # Three.js 3D web visualization
```

## Environment APIs

| Level | Class | Action Space | Description |
|-------|-------|-------------|-------------|
| 0 (Wheel) | `WheelEnv` | N×5 (4 wheels + kick) | Direct wheel velocity control |
| 1 (Velocity) | `VelocityEnv` | N×4 (vx, vy, vω, kick) | Robot-frame velocity control |
| 1.5 (Multi-Agent) | `MultiAgentEnv` | (N, 4) per agent | Ego-centric observations |
| 2 (Self-Play) | `SelfPlayEnv` | 2N×4 | Controls both teams |
| 2.1 (Skill) | `SkillEnv` | N×(skill_id + params) | Select from built-in skills |
| 4 (Coach) | `CoachEnv` | Role assignments + positions | Strategic decisions |

## Physics Model

- **Robot dynamics**: 4-wheel omnidirectional drive with Jacobian-based kinematics
- **Ball**: 3D rigid body with surface friction (F = -μmg·v̂), bounce (COR = 0.5)
- **Collisions**: Circle-circle for robot-robot and robot-ball, wall reflections
- **Kicks**: Flat kick (velocity impulse), chip kick (parabolic trajectory)
- **Dribbler**: Attractive force when ball contacts kicker face
- **Sub-stepping**: 5 sub-steps per frame for stability (configurable)

## Training Scenarios

| Scenario | Description |
|----------|-------------|
| `empty_field` | Open field, no opponents |
| `shoot_on_goal` | 1v0 shooting practice |
| `shoot_on_gk` | 1v1 against goalkeeper |
| `penalty_kick` | Standard penalty kick setup |
| `free_kick` | Free kick with wall |
| `corner_kick` | Corner kick setup |
| `dribble_and_shoot` | Navigate obstacles and shoot |
| `passing_drill` | Multi-robot passing |
| `1v1_attack` / `2v1_attack` / `3v2_attack` | Small-sided games |
| `goalkeeper_drill` | GK training scenarios |
| `breakaway` | Attacker vs rushing GK |
| `full_5v5` / `full_11v11` | Full matches |
| `ball_placement` | Precision placement drill |
| `multi_robot_formation` | Formation control |

## Configuration

All parameters are frozen JAX-compatible dataclasses:

```python
from grsax.config import make_config

# Default Division A (12m × 9m, 11v11)
cfg = make_config()

# Division B (9m × 6m, max 6 per team)
cfg = make_config(division="B")

# Custom robots per team
cfg = make_config(robots_per_team=5)
```

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

Recommended validation flow:

- Windows smoke: `& "$env:USERPROFILE\\anaconda3\\envs\\grsax\\python.exe" -m pytest tests/test_grsax.py -q`
- WSL full validation: `python -m pytest tests -q`
- Docker native demo: `docker compose up grsax-native`
- Docker GC demo: `docker compose --profile gc up grsax-gc ssl-game-controller`

See [examples/](examples/) for runnable scripts.

## License

MIT — see [LICENSE](LICENSE)
