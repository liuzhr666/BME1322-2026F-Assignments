@echo off
setlocal
set "GOMOKU_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%GOMOKU_PYTHON%" set "GOMOKU_PYTHON=python"
"%GOMOKU_PYTHON%" "%~dp0main.py" --gui %*
if errorlevel 1 pause
