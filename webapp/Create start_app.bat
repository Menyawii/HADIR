@echo off
title College Attendance System
color 0A
echo.
echo ================================================================
echo                   COLLEGE ATTENDANCE SYSTEM
echo ================================================================
echo.
echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo Python is installed ✓
echo.
echo Installing/Updating dependencies...
pip install Flask==2.3.3 Flask-SQLAlchemy==3.0.5 Werkzeug==2.3.7
pip install opencv-python-headless==4.8.1.78 numpy==1.24.3
pip install Pillow==10.0.1 python-dotenv==1.0.0

echo.
echo Dependencies installed ✓
echo.
echo Starting the College Attendance System...
echo.
echo ================================================================
echo                        ACCESS URLS
echo ================================================================
echo Local Access:    http://localhost:5000
echo Network Access:  http://your-ip-address:5000
echo ================================================================
echo.
echo Press Ctrl+C to stop the server
echo.

python run_windows.py

echo.
echo Server stopped.
pause
