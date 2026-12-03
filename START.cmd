@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "RUFLEX_BOOT=%~dp0.venv\Scripts\python.exe"
if defined RUFLEX_PYTHON set "RUFLEX_BOOT=%RUFLEX_PYTHON%"
if not exist "%RUFLEX_BOOT%" (
  echo RuFLEX Studio: Python environment missing. See README.md, Windows installation.
  if not "%RUFLEX_NONINTERACTIVE%"=="1" pause
  exit /b 1
)
"%RUFLEX_BOOT%" -B "%~dp0scripts\run_studio_windows.py"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" if not "%RUFLEX_NONINTERACTIVE%"=="1" pause
exit /b %RESULT%
