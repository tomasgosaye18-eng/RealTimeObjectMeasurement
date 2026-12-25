@echo off
REM  Run the full test suite:  .\run_tests
cd /d "%~dp0"
".venv\Scripts\python.exe" -m pytest tests/ -q
pause
