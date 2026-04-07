#!/usr/bin/env bash
set -e

echo "=== Rocky TTS Setup ==="
echo

# Detect OS
OS="$(uname -s)"

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found."
    if [ "$OS" = "Darwin" ]; then
        echo "  Install with: brew install python@3.11"
    else
        echo "  Install with: sudo apt install python3 python3-venv  (Debian/Ubuntu)"
        echo "             or: sudo dnf install python3               (Fedora)"
    fi
    exit 1
fi

# Check ffmpeg
if ! command -v ffmpeg &>/dev/null; then
    echo "ERROR: ffmpeg not found."
    if [ "$OS" = "Darwin" ]; then
        echo "  Install with: brew install ffmpeg"
    else
        echo "  Install with: sudo apt install ffmpeg"
    fi
    exit 1
fi

# Create venv if needed
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install
echo "Installing Python dependencies (this may take a few minutes)..."
source venv/bin/activate

pip install --upgrade pip -q
pip install TTS "transformers==4.44.0" "torch==2.5.1" "torchaudio==2.5.1"

# Download voice assets if missing
mkdir -p assets

if [ ! -f "assets/rocky_training_audio_scrubbed.wav" ]; then
    echo "Downloading voice training audio (22MB)..."
    curl -L -o assets/rocky_training_audio_scrubbed.wav \
        https://pedramamini.com/dropbox/rocky_training_audio_scrubbed.wav
fi

if [ ! -f "assets/rocky_voice.pth" ]; then
    echo "Downloading RVC model (55MB)..."
    curl -L -o assets/rocky_voice.pth \
        https://pedramamini.com/dropbox/rocky_voice.pth
fi

echo
echo "=== Setup complete! ==="
echo
echo "Run:  python rocky_say.py \"Hello friend!\""
echo "Test: python rocky_say.py --transform-only \"What do you mean?\""
echo
