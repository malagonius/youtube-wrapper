@echo off
REM Launch the YouTube Transcriber GUI using the project's venv Python.
set "ROOT=%~dp0.."
"%ROOT%\.venv\Scripts\python.exe" "%~dp0gui.py"
