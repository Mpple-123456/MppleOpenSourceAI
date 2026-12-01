@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

if "%~1"=="" (
  echo Usage: deploy_rental.bat user@host [remote_dir] [port]
  echo Example: deploy_rental.bat root@123.45.67.89 /data/coding
  echo Example with port: deploy_rental.bat root@123.45.67.89 /data/coding 2222
  exit /b 1
)

set HOST=%~1
set REMOTE=%~2
set PORT=%~3
if "%REMOTE%"=="" set REMOTE=/data/coding

set SSH_PORT_OPT=
set SCP_PORT_OPT=
if not "%PORT%"=="" (
  set SSH_PORT_OPT=-p %PORT%
  set SCP_PORT_OPT=-P %PORT%
)

ssh !SSH_PORT_OPT! %HOST% "mkdir -p %REMOTE%"
if errorlevel 1 exit /b 1

scp !SCP_PORT_OPT! -r ^
  README.md ^
  requirements.txt ^
  requirements-finetune.txt ^
  setup_env.sh ^
  setup_finetune.sh ^
  finetune.sh ^
  finetune_generate.sh ^
  run_rental_16g.sh ^
  configs ^
  scripts ^
  data\raw\compressed ^
  !HOST!:!REMOTE!/

echo Uploaded to !HOST!:!REMOTE!
endlocal
