@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. See docs\specs\browser-stock-screener-memo.md.
    pause
    exit /b 1
)
if not exist "outputs\browser-screener\snapshot.json" (
    echo Creating the local search snapshot. This can take a few minutes.
    ".venv\Scripts\python.exe" -X utf8 scripts\build_browser_screener_snapshot.py
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -X utf8 scripts\serve_browser_screener.py --open
if errorlevel 1 pause
