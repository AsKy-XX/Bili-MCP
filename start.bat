@echo off
cd /d "%~dp0"
set "UV_CACHE_DIR=%~dp0.uv\cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0.uv\python"
set "HF_HOME=%~dp0models"

echo Starting BiliMCP Server and Tunnel...
uv run python "launcher.py"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] BiliMCP exited with code %ERRORLEVEL%. Check logs\launcher.log.
    pause
    exit /b %ERRORLEVEL%
)
