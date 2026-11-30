@echo off
rem Starts Ellipsis. Uses the .venv folder next to this file if there is one.
if exist "%~dp0.venv\Scripts\activate.bat" call "%~dp0.venv\Scripts\activate.bat"
python "%~dp0ellipsis.py" %*
pause
