@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    set "PYTHON=python"
) else (
    set "PYTHON=py -3.11"
)

%PYTHON% -m pip install --upgrade pip
if errorlevel 1 exit /b 1

if "%1"=="standard" (
    %PYTHON% -m pip install -r requirements.txt pyinstaller
    if errorlevel 1 exit /b 1
    %PYTHON% prepare_models.py
    if errorlevel 1 exit /b 1
    %PYTHON% -m PyInstaller --noconfirm --onefile --windowed --name SpeechToText --collect-all faster_whisper --collect-all ctranslate2 --collect-all av --collect-all yt_dlp --collect-binaries imageio_ffmpeg --add-data "models;models" app.py
) else (
    %PYTHON% -m pip install -r requirements-diarization.txt pyinstaller
    if errorlevel 1 exit /b 1
    %PYTHON% prepare_models.py
    if errorlevel 1 exit /b 1
    %PYTHON% -m pip uninstall -y typing
    if errorlevel 1 exit /b 1
    %PYTHON% -m PyInstaller --noconfirm --onefile --windowed --name SpeechToText --collect-all faster_whisper --collect-all ctranslate2 --collect-all av --collect-all yt_dlp --collect-all resemblyzer --collect-all torch --collect-all librosa --collect-all numba --collect-all scipy --collect-all webrtcvad --collect-binaries imageio_ffmpeg --add-data "models;models" app.py
)
if errorlevel 1 exit /b 1

echo.
echo EXE: %CD%\dist\SpeechToText.exe
