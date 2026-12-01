@echo off
setlocal
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
if "%~1"=="" (
  "%PY%" scripts\inference_finetune.py --adapter-dir data\adapters\qwen25-coder-7b --prompt "Write a Python function to merge two sorted lists."
) else (
  "%PY%" scripts\inference_finetune.py %*
)
endlocal
