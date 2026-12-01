@echo off
setlocal
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
"%PY%" scripts\check_gpu.py
"%PY%" scripts\train.py --config configs\model_gpu_24g.json --batch-size 4 --grad-accum 4 --block-size 1024 --dtype auto --device cuda --steps 5000 --eval-every 250 --save-every 500 --log-every 20 %*
endlocal
