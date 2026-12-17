@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "VENV_PY=.venv\Scripts\python.exe"
set "RUN_PY=%VENV_PY%"

if not exist "data\training_runs\halpe26_v1\weights\best.pt" goto missing_weights
if not exist "web_app.py" goto missing_files
if not exist "tools\install_situp.py" goto missing_files

call :check_cuda "%VENV_PY%"
if not errorlevel 1 goto situp
call :check_cuda python
if errorlevel 1 goto prepare_venv
set "RUN_PY=python"
goto situp

:prepare_venv
if exist "%VENV_PY%" goto dependencies
py -3.11 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto py312
py -3.11 -m venv .venv
if errorlevel 1 goto failed
goto dependencies

:py312
py -3.12 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto system_python
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto dependencies

:system_python
python -c "import sys, struct; assert sys.version_info[:2] in ((3, 11), (3, 12)) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed

:dependencies
echo Installing PyTorch and torchvision for CUDA 13.0...
"%VENV_PY%" -m pip install --disable-pip-version-check --no-deps --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130
if errorlevel 1 goto failed
echo Installing RightMove dependencies...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements-web.txt torch==2.14.1+cu130 torchvision==0.29.1+cu130
if errorlevel 1 goto failed
"%VENV_PY%" -c "import cv2, numpy, torch, torchvision, ultralytics; torch.empty(1, device='cuda'); print('CUDA GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 goto failed

:situp
echo Preparing RTMPose and YOLOX for sit-ups...
"%RUN_PY%" -m tools.install_situp
if errorlevel 1 goto failed
echo Installation complete. Run Start-Web-Halpe26.bat.
if /i not "%~1"=="--no-pause" pause
exit /b 0

:check_cuda
"%~1" -c "import cv2, numpy, torch, torchvision, ultralytics; torch.empty(1, device='cuda')" >nul 2>&1
exit /b %errorlevel%

:missing_weights
echo Missing RightMove weights: data\training_runs\halpe26_v1\weights\best.pt
echo Copy best.pt from the working RightMove installation or extract the full archive.
goto failed

:missing_files
echo Copy the latest RightMove project files along with this installer.
goto failed

:missing_python
echo Install 64-bit Python 3.11 or 3.12 and enable Add Python to PATH.
goto failed

:failed
echo Installation failed. See the error above.
if /i not "%~1"=="--no-pause" pause
exit /b 1
