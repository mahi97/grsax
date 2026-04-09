# grsax — Claude Code Project Guide

## Project Overview
GPU-accelerated RoboCup SSL simulator in pure JAX. Reimplements grSim entirely in Python/JAX for massively parallel RL training.

## Architecture
- `grsax/physics/` — JAX physics engine (engine.py=960L, state.py, world.py)
- `grsax/envs/` — 6 Gymnax-style RL envs (base, centralized, multi_agent, high_level)
- `grsax/skills/` — 7 pure-JAX skills (goto, kick, chip, receive, dribble, mark)
- `grsax/roles/` — 4 roles with state machines (GK, attacker, defender, support)
- `grsax/coach/` — 10 plays, heuristic play selection, Hungarian role assignment
- `grsax/autoref/` — 13 game states, 10 foul types, full state machine
- `grsax/training/` — PPO + SAC in pure JAX (Flax networks)
- `grsax/scenarios/` — 20 predefined training scenarios
- `grsax/gui/app.py` — Three.js 3D browser GUI served via aiohttp
- `grsax/realtime/server.py` — WebSocket + UDP server (grSim-compatible)
- `grsax/proto/messages.py` — Pure-Python protobuf (no protoc needed)

## Key Commands
```bash
# Install
pip install -e ".[all]"

# WSL environment
conda env create -f environment.yml || conda env update -f environment.yml
conda activate grsax

# Test
pytest tests/ -v

# Lint
ruff check grsax/

# Native autonomous full-match GUI
python run_gui.py --control-blue coach --control-yellow coach --scenario full_11v11 --proof-dir proof/native-demo

# Official GC-fed GUI
python run_gui.py --control-blue coach --control-yellow coach --referee-mode gc --gc-referee-addr 224.5.23.1 --gc-referee-port 10003 --scenario full_11v11 --proof-dir proof/gc-demo

# Docker
docker compose up grsax-native
docker compose --profile gc up grsax-gc ssl-game-controller
```

## Development Environment
- **Primary**: WSL + conda env `grsax` (GPU/CUDA support for JAX)
- **Docker**: `python:3.10-slim` + `jax[cuda12]` for production
- **Windows**: OK for editing/linting, but final JAX GPU runs must be in WSL/Docker
- Python ≥ 3.10 required

## Code Style
- Pure JAX functions: no side effects, `jax.jit`/`vmap`/`pmap` compatible
- Frozen `chex.dataclass` for all state types
- ruff config: line-length=100, target=py310, rules=E/F/I/UP/B
- SI units throughout (meters, kg, seconds, radians)
- Coordinate system: X along field length, Y along field width, Z up

## Important Notes
- GUI file is `grsax/gui/app.py` (not `server.py` as README says)
- MAX_ROBOTS_PER_TEAM = 16 (compile-time constant for array sizing)
- All envs follow Gymnax API: reset(key, params) → (obs, state), step(key, state, action, params)
- Config is frozen — use `.replace()` for modifications
- `grsax/realtime/match.py` owns the authoritative native self-play runtime
- `--referee-mode builtin` uses the internal JAX referee; `--referee-mode gc` listens for official `SSL_Referee` packets
- Default GC listen endpoint is `224.5.23.1:10003`
- Proof bundles are written when `--proof-dir` is set
