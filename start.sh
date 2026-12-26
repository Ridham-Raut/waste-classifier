#!/usr/bin/env bash
# EcoSort - start the website on http://localhost:8000 (Mac / Linux)
set -e
cd "$(dirname "$0")"

echo
echo " EcoSort - starting..."
echo

# ---- Find Python ---------------------------------------------------------------
if command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo " Python was not found. Install Python 3.10, 3.11 or 3.12 from https://www.python.org/downloads/"
  exit 1
fi

# ---- Create a private Python environment (first run only) ----------------------
if [ ! -x ".venv/bin/python" ]; then
  echo " Creating Python environment in .venv ..."
  "$PY" -m venv .venv || {
    echo " Couldn't create the environment. On Ubuntu/Debian run: sudo apt install python3-venv"
    exit 1
  }
fi

# ---- Install libraries (first run only, takes a few minutes) -------------------
if [ ! -f ".venv/deps-installed.txt" ]; then
  echo " Installing libraries. This takes a few minutes the first time..."
  .venv/bin/python -m pip install --upgrade pip
  if ! .venv/bin/python -m pip install -r backend/requirements.txt; then
    echo
    echo " Setup failed. Scroll up to see the error."
    echo " If it mentions TensorFlow, check you have Python 3.10, 3.11 or 3.12 (64-bit)."
    echo " To retry from scratch: rm -rf .venv && ./start.sh"
    exit 1
  fi
  echo installed > .venv/deps-installed.txt
fi

# ---- Run the server (it also serves the website) -------------------------------
echo
echo " Opening http://localhost:8000 in your browser."
echo " Keep this terminal open while you use the site. Press Ctrl+C to stop."
echo
cd backend
OPEN_BROWSER=1 exec ../.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
