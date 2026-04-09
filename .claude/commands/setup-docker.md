# setup-docker

Build the Docker image and prepare the GPU demo flow.

```bash
docker compose build grsax-native grsax-gc
docker compose run --rm --gpus all grsax-native python -m pytest tests/test_grsax.py -q
```

Use `docker compose up grsax-native` for the built-in referee demo, or
`docker compose --profile gc up grsax-gc ssl-game-controller` for the official GC-fed demo.
