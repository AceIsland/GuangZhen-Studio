@echo off
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\Documents\ComfyUI\.venv\Scripts\python.exe"
if defined GZ_COMFY_PROFILE set "PY=%GZ_COMFY_PROFILE%\.venv\Scripts\python.exe"
if defined GZ_COMFY_PY set "PY=%GZ_COMFY_PY%"
if not exist "%PY%" (
  echo ComfyUI Python not found. Please check the path in Start.cmd.
  pause
  exit /b 1
)
"%PY%" -X utf8 -B studio.py
if errorlevel 1 pause
