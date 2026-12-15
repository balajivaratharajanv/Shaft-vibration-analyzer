# Shaft Vibration Analyzer

Acoustic and vibration fault classification tool for constant-speed rotating machinery (electric motors, pumps, fans, spindles). Combines a Python-trained Random Forest classifier (`scikit-learn`), client-side FFT/STFT signal processing, and an online Gemini API voice & Q&A assistant.

## Features
- **Signal Processing:** Radix-2 FFT (`N=8192`), Rectangular/Hann windowing, linear/dB amplitude scaling, interactive hover crosshairs, and 256-point STFT spectrogram.
- **11-Feature Extraction:** RMS, Crest Factor, Kurtosis, Skewness, 1x/2x/3x FFT peaks, 1.5–3 kHz bearing-band energy, Spectral Centroid, Spectral Bandwidth, and Zero-Crossing Rate.
- **ML Classification:** 40-tree Random Forest (`Healthy`, `Rotor Imbalance`, `Shaft Misalignment`, `Bearing Wear`) with per-tree vote visualization, anomaly `z`-score, and in-browser custom RF calibration.
- **Online AI & Voice:** Telemetry-aware Gemini API Q&A with browser speech-to-text input (`Speak`) and text-to-speech replies.
- **Acquisition & Export:** Multi-file `.wav` upload (8/16/24-bit PCM and 32-bit float), live microphone capture, and session CSV export.

## Repository Structure
- `index.html` — Standalone web frontend (ready for GitHub Pages).
- `train_model.py` — Python script to generate training data, train the Random Forest, and export `rf_model.json`.
- `requirements.txt` — Python dependencies for model training.

## Running Locally or on GitHub Pages
1. Open `index.html` directly in a modern browser, or enable **Settings → Pages → Deploy from branch (`main` / root)** on GitHub.
2. In the **Online AI & Voice** tab, enter your Gemini API key (stored only in your browser's `localStorage`; never committed to the repository).
3. Click **Open .wav** or **Record Mic** to analyze a signal.

## Retraining the Model in Python
```bash
pip install -r requirements.txt
python train_model.py
```
