@echo off
echo Starting Django Development Server...
echo.

REM Activate virtual environment
call "C:\Users\manis\Desktop\marelli_before_final project07082025\marelli_before_final project\env\Scripts\activate.bat"

REM Check if activation was successful
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo Virtual environment activated successfully!
echo.

REM Start Django server
echo Starting Django server at http://127.0.0.1:8000/
echo.
start "" "http://127.0.0.1:8000/api/ml/"

REM Run Django server
python "C:\Users\manis\Desktop\marelli_before_final project07082025\marelli_before_final project\manage.py" runserver 127.0.0.1:8000

REM Keep window open if server stops
echo.
echo Server stopped. Press any key to exit...
pause