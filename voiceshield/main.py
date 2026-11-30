"""
VoiceShield - Real-Time Human vs AI Voice Detector
====================================================
Main application with live microphone detection and drag & drop file analysis.

Author: VoiceShield Team
License: MIT
"""

import sys
import os
import torch
import librosa
import numpy as np
import sounddevice as sd
from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                             QVBoxLayout, QHBoxLayout, QPushButton, QFrame,
                             QFileDialog)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QDragEnterEvent, QDropEvent


# ============================================================
# CONFIGURATION
# ============================================================
MODEL_ID = "MelodyMachine/Deepfake-audio-detection-V2"
SAMPLE_RATE = 16000
CHUNK_DURATION = 3  # seconds
CHUNK_SIZE = SAMPLE_RATE * CHUNK_DURATION


# ============================================================
# LOAD THE MODEL ONCE AT STARTUP
# ============================================================
print("Loading pre-trained model (this might take a second)...")

try:
    EXTRACTOR = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    MODEL = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    EXTRACTOR = None
    MODEL = None


# ============================================================
# CLASSIFIER LOGIC
# ============================================================
def classify_audio(audio_data: np.ndarray):
    """Classify audio data as Human or AI-Generated."""
    if not MODEL or not EXTRACTOR:
        raise Exception("Model is not loaded.")

    inputs = EXTRACTOR(audio_data, sampling_rate=SAMPLE_RATE, return_tensors="pt")

    with torch.no_grad():
        logits = MODEL(**inputs).logits

    predicted_class = torch.argmax(logits).item()
    confidence = torch.softmax(logits, dim=1).max().item()

    if predicted_class == 0:
        label = "Human"
    else:
        label = "AI-Generated"

    return label, confidence


# ============================================================
# BACKGROUND THREAD FOR LIVE MICROPHONE LISTENING
# ============================================================
class AudioThread(QThread):
    result_signal = pyqtSignal(str, float)

    def __init__(self):
        super().__init__()
        self.is_listening = True
        self.chunk_size = CHUNK_SIZE

    def run(self):
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
            while self.is_listening:
                audio_chunk, overflowed = stream.read(self.chunk_size)
                audio_data = audio_chunk.flatten()

                # Skip processing if the audio is completely silent
                if np.abs(audio_data).mean() < 0.01:
                    continue

                try:
                    label, confidence = classify_audio(audio_data)
                    self.result_signal.emit(label, confidence)
                except Exception as e:
                    print(f"Processing error: {e}")

    def stop(self):
        self.is_listening = False
        self.wait()


# ============================================================
# DROP ZONE WIDGET (For file drag & drop)
# ============================================================
class DropZone(QFrame):
    def __init__(self, on_file_dropped, parent=None):
        super().__init__(parent)
        self.on_file_dropped = on_file_dropped
        self.setAcceptDrops(True)
        self.setMinimumSize(500, 150)
        self.setStyleSheet("""
            QFrame {
                border: 3px dashed #888;
                border-radius: 15px;
                background-color: #f5f7fa;
            }
        """)
        layout = QVBoxLayout(self)
        label = QLabel("Drag & Drop Audio File Here\n(.wav, .mp3, .flac)")
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("font-size: 14px; color: #555;")
        layout.addWidget(label)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if any(url.toLocalFile().lower().endswith(('.wav', '.mp3', '.flac', '.ogg')) for url in urls):
                event.acceptProposedAction()
                self.setStyleSheet("""
                    QFrame {
                        border: 3px dashed #4a90e2;
                        border-radius: 15px;
                        background-color: #d8e7ff;
                    }
                """)

    def dragLeaveEvent(self, event):
        self.setStyleSheet("""
            QFrame {
                border: 3px dashed #888;
                border-radius: 15px;
                background-color: #f5f7fa;
            }
        """)

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("""
            QFrame {
                border: 3px dashed #888;
                border-radius: 15px;
                background-color: #f5f7fa;
            }
        """)
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
                self.on_file_dropped(file_path)
        event.acceptProposedAction()


# ============================================================
# MAIN APPLICATION WINDOW
# ============================================================
class VoiceDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VoiceShield - Real-Time Human vs AI Voice Detector")
        self.resize(640, 600)
        self.setStyleSheet("background-color: #ffffff;")

        self.audio_thread = AudioThread()
        self.audio_thread.result_signal.connect(self.update_live_result)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(15)
        layout.setContentsMargins(30, 30, 30, 30)

        # Title
        title = QLabel("VoiceShield - AI Voice Detector")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 20, QFont.Bold))
        title.setStyleSheet("color: #2c3e50;")
        layout.addWidget(title)

        # --- LIVE DETECTION SECTION ---
        live_header = QLabel("Real-Time Live Detection")
        live_header.setFont(QFont("Arial", 14, QFont.Bold))
        live_header.setStyleSheet("color: #34495e;")
        layout.addWidget(live_header)

        self.live_box = QFrame()
        self.live_box.setMinimumHeight(120)
        self.live_box.setStyleSheet("""
            QFrame {
                border: 3px dashed #888;
                border-radius: 15px;
                background-color: #f5f7fa;
            }
        """)
        box_layout = QVBoxLayout(self.live_box)
        self.status_label = QLabel("Click 'Start Listening' to begin")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 16px; color: #555;")
        box_layout.addWidget(self.status_label)
        layout.addWidget(self.live_box)

        # Live buttons
        button_layout = QHBoxLayout()
        self.start_btn = QPushButton("Start Listening")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60; color: white; border: none;
                padding: 10px 20px; border-radius: 8px; font-size: 14px;
            }
            QPushButton:hover { background-color: #1e8449; }
        """)
        self.start_btn.clicked.connect(self.start_listening)
        button_layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Stop Listening")
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c; color: white; border: none;
                padding: 10px 20px; border-radius: 8px; font-size: 14px;
            }
            QPushButton:hover { background-color: #c0392b; }
        """)
        self.stop_btn.clicked.connect(self.stop_listening)
        button_layout.addWidget(self.stop_btn)
        layout.addLayout(button_layout)

        # --- FILE ANALYSIS SECTION ---
        file_header = QLabel("Analyze Audio File")
        file_header.setFont(QFont("Arial", 14, QFont.Bold))
        file_header.setStyleSheet("color: #34495e;")
        layout.addWidget(file_header)

        self.drop_zone = DropZone(self.handle_file)
        layout.addWidget(self.drop_zone)

        browse_btn = QPushButton("Browse Audio File")
        browse_btn.setCursor(Qt.PointingHandCursor)
        browse_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90e2; color: white; border: none;
                padding: 10px 20px; border-radius: 8px; font-size: 14px;
            }
            QPushButton:hover { background-color: #357ab8; }
        """)
        browse_btn.clicked.connect(self.browse_file)
        layout.addWidget(browse_btn, alignment=Qt.AlignCenter)

        # --- RESULT DISPLAY ---
        self.result_label = QLabel("Result will appear here")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setFont(QFont("Arial", 16, QFont.Bold))
        self.result_label.setStyleSheet("color: #7f8c8d;")
        self.result_label.setMinimumHeight(80)
        layout.addWidget(self.result_label)

    def start_listening(self):
        self.status_label.setText("LISTENING TO MICROPHONE...")
        self.status_label.setStyleSheet("font-size: 16px; color: #e74c3c;")
        self.result_label.setText("Analyzing live audio...")
        self.result_label.setStyleSheet("color: #f39c12; font-size: 16px;")
        self.audio_thread.is_listening = True
        self.audio_thread.start()

    def stop_listening(self):
        self.audio_thread.stop()
        self.status_label.setText("Listening Stopped")
        self.status_label.setStyleSheet("font-size: 16px; color: #555;")

    def browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Audio File", "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg)")
        if path:
            self.handle_file(path)

    def handle_file(self, file_path):
        self.result_label.setText("Analyzing...")
        self.result_label.setStyleSheet("color: #f39c12; font-size: 16px;")
        QApplication.processEvents()

        if not os.path.exists(file_path):
            self.result_label.setText("Error: File not found!")
            self.result_label.setStyleSheet("color: #e74c3c; font-size: 14px;")
            return

        try:
            waveform, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
            label, confidence = classify_audio(waveform)
            self.show_result(label, confidence)
        except Exception as e:
            self.result_label.setText(f"Error: {str(e)}")
            self.result_label.setStyleSheet("color: #e74c3c; font-size: 14px;")

    def update_live_result(self, label, confidence):
        self.show_result(label, confidence)

    def show_result(self, label, confidence):
        if label == "Human":
            color = "#27ae60"
            icon = "[H]"
        else:
            color = "#e74c3c"
            icon = "[AI]"

        self.result_label.setText(
            f"{icon} {label} Voice\nConfidence: {confidence*100:.2f}%")
        self.result_label.setStyleSheet(
            f"color: {color}; font-size: 22px; font-weight: bold;")

    def closeEvent(self, event):
        self.audio_thread.stop()
        event.accept()


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VoiceDetectorApp()
    window.show()
    sys.exit(app.exec_())
