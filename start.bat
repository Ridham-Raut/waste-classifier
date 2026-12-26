@echo off
setlocal
title EcoSort - waste classifier
cd /d "%~dp0"

echo.
echo  EcoSort - starting...
echo.

rem ---- Find Python ------------------------------------------------------------
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo  Python was not found.
    echo  Install Python 3.10, 3.11 or 3.12 from https://www.python.org/downloads/
    echo  and tick "Add Python to PATH" during setup. Then run this file again.
    echo.
    pause
    exit /b 1
)

rem ---- Create a private Python environment (first run only) -------------------
if not exist ".venv\Scripts\python.exe" (
    echo  Creating Python environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :fail
)

rem ---- Install libraries (first run only, takes a few minutes) ----------------
if not exist ".venv\deps-installed.txt" (
    echo  Installing libraries. This takes a few minutes the first time...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r backend\requirements.txt
    if errorlevel 1 goto :fail
    echo installed> ".venv\deps-installed.txt"
)

rem ---- Run the server (it also serves the website) ----------------------------
echo.
echo  Opening http://localhost:8000 in your browser.
echo  Keep this window open while you use the site. Press Ctrl+C to stop.
echo.
set "OPEN_BROWSER=1"
cd backend
"..\.venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
cd ..
pause
exit /b 0

:fail
echo.
echo  Setup failed. Scroll up to see the error.
echo  If the error mentions TensorFlow, check you have Python 3.10, 3.11 or 3.12 (64-bit).
echo  To retry from scratch, delete the .venv folder and run start.bat again.
echo.
pause
exit /b 1
