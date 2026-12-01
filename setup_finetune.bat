@echo off
setlocal
cd /d "%~dp0"
call "%~dp0setup_env.bat"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python -m pip install --disable-pip-version-check -r requirements-finetune.txt
echo Fine-tuning dependencies ready.
endlocal
