@echo off
setlocal enabledelayedexpansion
rem Launch the GUI with a working Python >= 3.10.
rem Each candidate is probed by actually running it, so a placeholder
rem interpreter that exits without output (e.g. the WindowsApps stub)
rem is rejected instead of silently failing.

rem 1) Honour an explicit override first.
if defined GOMOKU_PYTHON (
    "%GOMOKU_PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
    if !errorlevel! equ 0 (
        "%GOMOKU_PYTHON%" "%~dp0main.py" --gui %*
        set "RC=!errorlevel!"
        if !RC! neq 0 pause
        exit /b !RC!
    )
    echo [start_gui] GOMOKU_PYTHON is set but not a usable Python 3.10+: "%GOMOKU_PYTHON%"
)

rem 2) Probe the usual launchers and locations in order.
for %%C in (
    "py -3"
    "python"
    "python3"
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "C:\Python313\python.exe"
    "C:\Python312\python.exe"
    "D:\anaconda\python.exe"
) do (
    %%~C -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
    if !errorlevel! equ 0 (
        %%~C "%~dp0main.py" --gui %*
        set "RC=!errorlevel!"
        if !RC! neq 0 pause
        exit /b !RC!
    )
)

echo [start_gui] No working Python 3.10+ found.
echo [start_gui] Install Python 3.10+ (with Tk) or set GOMOKU_PYTHON to its full path, e.g.
echo [start_gui]   set GOMOKU_PYTHON=C:\path\to\python.exe
echo [start_gui] Note: the Windows Store "python" placeholder does not work.
pause
exit /b 1
