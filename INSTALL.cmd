@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONDONTWRITEBYTECODE=1"
rem The documented Python 3.13 is preferred. No global installation is made.
py -3.13 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py313
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py3
python -c "import sys" >nul 2>&1
if not errorlevel 1 goto python
 echo Python 3.11+ x64 is required. See START_HERE_RU.md.
goto failed
:py313
py -3.13 -u "%~dp0scripts\install_studio_windows.py"
goto installed
:py3
py -3 -u "%~dp0scripts\install_studio_windows.py"
goto installed
:python
python -u "%~dp0scripts\install_studio_windows.py"
:installed
if errorlevel 1 goto failed
rem Do not use a previous installation selected by an inherited override.
if "%RUFLEX_INSTALL_ONLY%"=="1" exit /b 0
set "RUFLEX_PYTHON="
set "VITE_RUFLEX_UI_LANG=ru"
call "%~dp0START.cmd"
exit /b %ERRORLEVEL%
:failed
echo INSTALL_FAILED: install.log
if not "%RUFLEX_NONINTERACTIVE%"=="1" pause
exit /b 1
