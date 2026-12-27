@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python was not found in PATH.
  echo Activate a Python 3.10+ environment with numpy, scipy and opencv-python installed, or run:
  echo   conda activate rppg-toolbox
  echo   python app\server.py
  pause
  exit /b 1
)
python app\server.py %*
if errorlevel 1 pause
endlocal
