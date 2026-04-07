@echo off
echo === Rocky TTS Setup ===
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install from python.org
    exit /b 1
)

REM Check ffmpeg
ffmpeg -version >nul 2>&1
if errorlevel 1 (
    echo ERROR: ffmpeg not found. Install with: choco install ffmpeg
    exit /b 1
)

REM Create venv if it doesn't exist
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate and install
echo Installing Python dependencies (this may take a few minutes)...
call venv\Scripts\activate.bat

pip install --upgrade pip
pip install "torch==2.5.1" "torchaudio==2.5.1" --index-url https://download.pytorch.org/whl/cpu
pip install TTS "transformers==4.44.0"

REM Download voice assets if missing
if not exist "assets\" mkdir assets

if not exist "assets\rocky_training_audio_scrubbed.wav" (
    echo Downloading voice training audio (22MB)...
    curl -L -o assets\rocky_training_audio_scrubbed.wav https://pedramamini.com/dropbox/rocky_training_audio_scrubbed.wav
)

if not exist "assets\rocky_voice.pth" (
    echo Downloading RVC model (55MB)...
    curl -L -o assets\rocky_voice.pth https://pedramamini.com/dropbox/rocky_voice.pth
)

echo.
echo === Setup complete! ===
echo.
echo Run:  python rocky_say.py "Hello friend!"
echo Test: python rocky_say.py --transform-only "What do you mean?"
echo.
