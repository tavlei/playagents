@echo off
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo Install uv from https://docs.astral.sh/uv/ or open Racing.html to play offline.
    pause
    exit /b 1
)
uv run --locked --no-dev --python 3.12 python -m playagents studio --runs runs --port 0 --open
if errorlevel 1 pause
