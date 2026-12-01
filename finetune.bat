@echo off
setlocal
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
if "%~1"=="" (
  "%PY%" scripts\finetune.py --config configs\finetune_qwen25_7b_24g.json
) else (
  "%PY%" scripts\finetune.py %*
)
endlocal
