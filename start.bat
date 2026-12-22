@echo off
cd /d "%~dp0"
if exist .venv\ready.txt goto voice
echo First run: setting up, this takes a minute...
if exist .venv\Scripts\python.exe goto install
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto fail
%PY% -m venv .venv
if errorlevel 1 goto fail
:install
.venv\Scripts\python.exe -m pip install PySide6
if errorlevel 1 goto fail
echo ok> .venv\ready.txt
:voice
if exist .venv\voices.txt goto run
echo Adding the voice add-ons. This happens once...
.venv\Scripts\python.exe -m pip install --only-binary=:all: pywhispercpp sherpa-onnx
if not errorlevel 1 echo ok> .venv\voices.txt
:run
start "" .venv\Scripts\pythonw.exe lantern.py
exit /b
:fail
echo Setup failed. Send Claude a screenshot of this window.
pause
