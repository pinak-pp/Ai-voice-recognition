# VoiceShield - Real-Time AI Voice Detection

AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks.

## Problem

AI voice cloning tools (ElevenLabs, OpenAI TTS) can clone a person's voice from just 3 seconds of audio. Scammers use this to execute voice phishing (vishing) attacks, bypass voice biometric authentication, and impersonate executives. Existing detection tools only analyze audio AFTER the call ends — too late to prevent fraud.

## Solution

VoiceShield is a desktop application that detects AI-generated voices **in real-time** during live phone calls. It captures audio from the microphone, processes it in 3-second chunks, and uses a pre-trained PyTorch deep learning model to classify the voice as Human or AI-Generated. If an AI voice is detected, a red alert flashes instantly on screen.

## Features

- **Real-Time Live Detection** — Captures microphone audio in 3-second sliding windows
- **File Analysis** — Drag & drop .wav, .mp3, .flac files for instant analysis
- **Instant Visual Alerts** — Green for Human, Red for AI-Generated
- **Confidence Score** — Displays prediction confidence percentage
- **Multi-Threaded Architecture** — QThread ensures zero UI freeze during AI inference
- **Silence Detection** — Skips processing silent audio to save CPU
- **Fully Local** — No internet required, audio never leaves your device
- **CPU-Only** — No GPU required, runs on standard laptops

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| AI Framework | PyTorch |
| Pre-trained Model | HuggingFace Transformers (MelodyMachine/Deepfake-audio-detection-V2) |
| Audio Capture | sounddevice |
| Audio Processing | librosa |
| GUI Framework | PyQt5 |
| Threading | QThread, pyqtSignal |

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/voiceshield.git
cd voiceshield

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Run the application
python main.py
```

## How to Use

### Live Call Detection
1. Open the app and click **Start Listening**
2. Put your phone call on speakerphone near your laptop microphone
3. The app will analyze the voice in real-time
4. Green = Human Voice, Red = AI-Generated Voice
5. Click **Stop Listening** when done

### File Analysis
1. Drag and drop an audio file (.wav, .mp3, .flac) into the drop zone
2. Or click **Browse Audio File** to select a file
3. Result appears instantly with confidence score

## Architecture

```
Microphone → sounddevice (capture 3s) → numpy (silence check)
    → HuggingFace Extractor (features) → PyTorch (inference)
    → pyqtSignal → PyQt5 GUI (display result)
```

## Performance

| Metric | Value |
|--------|-------|
| Overall Accuracy | 93.3% |
| Processing Latency | 0.58 sec |
| End-to-End Latency | 3.58 sec |
| Memory Usage | ~585 MB |
| CPU Usage (peak) | ~45% |
| GPU Required | No |

## Dataset References

- ASVspoof Challenge: https://www.asvspoof.org/
- Model: https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2

## Future Improvements

- Direct VoIP stream integration (WebRTC/Twilio)
- Mobile app version (Android/iOS)
- ONNX model export for faster inference
- Fine-tuning on latest ElevenLabs voices
- Multi-language support

## License

MIT License — see [LICENSE](LICENSE) file for details.

## Team

Built for Smart India Hackathon 2026 — Problem Statement ID: 104
