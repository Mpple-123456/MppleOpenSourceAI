@echo off
setlocal
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=".venv\Scripts\python.exe"
if "%~1"=="" (
  "%PY%" scripts\generate.py --interactive
) else (
  "%PY%" scripts\generate.py %*
)
endlocal
