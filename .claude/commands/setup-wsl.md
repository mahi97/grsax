# setup-wsl

Prepare the WSL environment for GPU-native development.

```bash
eval "$(conda shell.bash hook)"
conda env create -f environment.yml || conda env update -f environment.yml
conda activate grsax
python -m pip install --upgrade pip
python -m pytest tests/test_grsax.py -q
```
