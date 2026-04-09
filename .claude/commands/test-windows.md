# test-windows

Windows is for light smoke coverage only.

```powershell
& "$env:USERPROFILE\anaconda3\envs\grsax\python.exe" -m pytest tests/test_grsax.py -q
& "$env:USERPROFILE\anaconda3\envs\grsax\python.exe" run_gui.py --help
```
