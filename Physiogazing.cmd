@echo off
setlocal
pushd "%~dp0desktop" || exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -I -S -B -X utf8 launch.py
) else (
    python -I -S -B -X utf8 launch.py
)
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" (
    echo See desktop\README.md for installation and troubleshooting.
    pause
)
exit /b %result%
