@echo off
title LPU Central Library - A Seat to Study
cd /d "%~dp0"
echo ==========================================
echo   LPU CENTRAL LIBRARY - SEAT BOOKING
echo ==========================================
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10 or newer and tick "Add Python to PATH".
  pause
  exit /b 1
)
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate
echo Installing required packages...
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Starting Streamlit...
python -m streamlit run app.py
pause
