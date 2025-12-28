@echo off
echo Building Marelli Nut Detection Executable...
echo.

REM Activate virtual environment
call venv\Scripts\activate

REM Install PyInstaller if not installed
pip install pyinstaller

REM Clean previous builds
if exist "dist" rmdir /s /q "dist"
if exist "build" rmdir /s /q "build"

REM Build the executable
pyinstaller marelli_app.spec

echo.
echo Build complete! 
echo Executable location: dist\MarelliNutDetection.exe
echo.
pause