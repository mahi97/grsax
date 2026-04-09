# run-native-demo

Launch the autonomous native self-play demo with proof output.

```bash
eval "$(conda shell.bash hook)"
conda activate grsax
python run_gui.py \
  --control-blue coach \
  --control-yellow coach \
  --scenario full_11v11 \
  --referee-mode builtin \
  --proof-dir proof/native-demo
```

Open `http://localhost:8080` and the proof bundle will be updated under
`proof/native-demo/`.
