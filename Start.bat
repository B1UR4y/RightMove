@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "RUN_PY=.venv\Scripts\python.exe"
if not exist "%RUN_PY%" goto system
call :check_cuda "%RUN_PY%"
if not errorlevel 1 goto start

:system
call :check_cuda python
if errorlevel 1 goto install
set "RUN_PY=python"
goto start

:install
call "%~dp0Install-Web.bat" --no-pause
if errorlevel 1 goto failed

:start
"%RUN_PY%" web_app.py %*
if not errorlevel 1 exit /b 0

:failed
echo RightMove could not start. Check the Python and CUDA messages above.
pause
exit /b 1

:check_cuda
"%~1" -c "import cv2, numpy, torch, torchvision, ultralytics; torch.empty(1, device='cuda')" >nul 2>&1
exit /b %errorlevel%
