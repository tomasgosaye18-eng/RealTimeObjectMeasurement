@echo off
REM =============================================================
REM  Real-Time Object Detection and Measurement - GUI launcher
REM  Equivalent of "npm run dev": just type  .\run
REM =============================================================

cd /d "%~dp0"

IF NOT EXIST ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo Create it first:
    echo     python -m venv .venv
    echo     .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m src.gui.main
