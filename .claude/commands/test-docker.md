# test-docker

Run focused container checks for the GPU-ready image.

```bash
docker compose build grsax-native
docker compose run --rm --gpus all grsax-native python -m pytest tests/test_grsax.py -q
docker compose run --rm --gpus all grsax-native python run_gui.py --help
```
