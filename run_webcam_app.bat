@echo off
setlocal
rem Always run relative to this script's own folder, even when double-clicked from elsewhere.
cd /d "%~dp0"

set "PY_EXE="

rem 1) Explicit user override: set RPPG_PYTHON=C:\path\to\python.exe
if defined RPPG_PYTHON if exist "%RPPG_PYTHON%" set "PY_EXE=%RPPG_PYTHON%"

rem 2) Currently activated Conda environment
if not defined PY_EXE if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PY_EXE=%CONDA_PREFIX%\python.exe"

rem 3) Common Conda locations and the environment names used by this project
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\envs\rppg-toolbox\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\envs\rppg-toolbox\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\envs\rppg-monitor\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\envs\rppg-monitor\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\envs\rppg-toolbox\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\envs\rppg-toolbox\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniconda3\envs\rppg-monitor\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\envs\rppg-monitor\python.exe"
if not defined PY_EXE if exist "%USERPROFILE%\miniforge3\envs\rppg-toolbox\python.exe" set "PY_EXE=%USERPROFILE%\miniforge3\envs\rppg-toolbox\python.exe"
if not defined PY_EXE if exist "C:\ProgramData\anaconda3\envs\rppg-toolbox\python.exe" set "PY_EXE=C:\ProgramData\anaconda3\envs\rppg-toolbox\python.exe"

rem 4) Fallback to "python" on PATH, but only if numpy, scipy and OpenCV actually import
if not defined PY_EXE (
  python -c "import numpy, scipy, cv2" >nul 2>nul
  if not errorlevel 1 set "PY_EXE=python"
)

if not defined PY_EXE (
  echo ============================================================
  echo  Could not find Python with numpy, scipy and opencv installed.
  echo  Open "Anaconda Prompt" once and run these lines:
  echo.
  echo    conda create -n rppg-monitor python=3.10 -y
  echo    conda activate rppg-monitor
  echo    pip install -r "%~dp0requirements.txt"
  echo.
  echo  After that, double-click run_webcam_app.bat again.
  echo ============================================================
  pause
  exit /b 1
)

echo Using Python: %PY_EXE%
"%PY_EXE%" "%~dp0app\server.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo Server exited with code %RC%. If port 8765 is already in use, close the older console window first.
  pause
)
exit /b %RC%
