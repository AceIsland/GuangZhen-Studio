@echo off
setlocal
set "PY=%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe"
if defined GZ_COMFY_PROFILE set "PY=%GZ_COMFY_PROFILE%\.venv\Scripts\python.exe"
if defined GZ_COMFY_PY set "PY=%GZ_COMFY_PY%"
if not exist "%PY%" (
    echo ComfyUI Python was not found at "%PY%".
    pause
    exit /b 1
)
echo Opening local ComfyUI...
"%PY%" -X utf8 -B "%~dp0open_studio.py"
if errorlevel 1 pause
