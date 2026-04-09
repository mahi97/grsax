# test-wsl

Run the full Python test suite in the WSL `grsax` environment.

```bash
eval "$(conda shell.bash hook)"
conda activate grsax
python -m pytest tests -v
```
