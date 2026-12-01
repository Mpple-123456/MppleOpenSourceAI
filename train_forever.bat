@echo off
setlocal
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe

if "%CONFIG%"=="" set CONFIG=configs\finetune_qwen25_3b_16g.json
if "%OUT_ROOT%"=="" set OUT_ROOT=data\adapters\qwen25-coder-3b-forever
if "%CYCLE_STEPS%"=="" set CYCLE_STEPS=300
if "%MAX_CYCLES%"=="" set MAX_CYCLES=0
if "%BASE_SEED%"=="" set BASE_SEED=42

if not exist "%OUT_ROOT%" mkdir "%OUT_ROOT%"
set CYCLE=0

:loop
set /a CYCLE+=1
if not "%MAX_CYCLES%"=="0" if %CYCLE% GTR %MAX_CYCLES% goto :done
for /f "tokens=1-3 delims=/- " %%a in ('date /t') do set STAMP=%%c%%a%%b
for /f "tokens=1-2 delims=: " %%a in ('time /t') do set STAMP=%STAMP%-%%a%%b
set OUT_DIR=%OUT_ROOT%\cycle-%STAMP%

set /a OFFSET=(%CYCLE% * 7919) %% 100000
set /a SEED=%BASE_SEED% + %CYCLE%
set ARGS=--config %CONFIG% --out-dir %OUT_DIR% --steps %CYCLE_STEPS% --skip-examples %OFFSET% --seed %SEED%
if not "%START_ADAPTER%"=="" set ARGS=%ARGS% --resume-adapter %START_ADAPTER%

"%PY%" scripts\finetune.py %ARGS% %*
set START_ADAPTER=%OUT_DIR%
echo cycle %CYCLE% finished; next cycle resumes from %OUT_DIR%
goto :loop

:done
endlocal
