# grsax Claude Workspace

This repo keeps Claude/Codex setup local to the project.

- Use the command docs in `.claude/commands/` for WSL, Docker, smoke tests, and demo runs.
- Prefer WSL `conda activate grsax` for real JAX work.
- Treat Windows as editing and lightweight smoke-test only.
- System Claude/Codex skills are already available globally; this repo does not require extra global skill installs.
- Native self-play with the built-in referee is the primary demo path.
- Official `ssl-game-controller` support is available through `--referee-mode gc`, which listens for `SSL_Referee` packets on `224.5.23.1:10003` by default.
