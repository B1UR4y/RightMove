@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "HALPE_WEIGHTS=data\training_runs\halpe26_v1\weights\best.pt"

if not exist "%HALPE_WEIGHTS%" goto missing_weights
call "%~dp0Start.bat" --model "%HALPE_WEIGHTS%" %*
exit /b %errorlevel%

:missing_weights
echo Halpe-26 weights are missing: %HALPE_WEIGHTS%
echo Extract the entire RightMove archive before launching.
pause
exit /b 1
