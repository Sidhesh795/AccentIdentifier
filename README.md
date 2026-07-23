# 🎙️ Accent Identifier

A deep learning pipeline that classifies **English accents from audio recordings**. Audio is converted into a set of MFCC, spectral, rhythm, and chroma features, then fed into a dense neural network classifier. A Streamlit web app lets you upload a clip and get an instant prediction.

## Features

- 🔊 **Audio feature extraction** — MFCCs, spectral centroid/rolloff/bandwidth, tempo, zero-crossing rate, and chroma features via `librosa`
- 🧠 **Neural network classifier** built with TensorFlow/Keras, with class-weight balancing for imbalanced accent data
- 📊 **End-to-end pipeline** — preprocessing → feature extraction → training → evaluation, runnable with a single command
- 🖥️ **Streamlit web app** for interactive predictions, complete with waveform and spectrogram visualizations
- ⚙️ **Config-driven** — all data paths, audio parameters, and model hyperparameters live in `configs/config.yaml`

## Supported Accents

The model currently classifies 14 English accent categories:

| | | |
|---|---|---|
| Australian English | Canadian English | England English |
| Filipino | General American English | India and South Asia |
| Irish English | Latin American | New Zealand English |
| Scottish English | Southern African | UK Southern English |
| United States English | Welsh English | |

## Project Structure

```
AccentIdentifier/
├── configs/
│   └── config.yaml           # Data paths, audio & model hyperparameters
├── models/
│   ├── checkpoints/          # Saved model checkpoints (per-epoch)
│   └── class_names.txt       # Accent label list
├── scripts/
│   ├── 01_preprocess_data.py # Clean & organize raw audio clips
│   ├── 02_extract_features.py# Extract MFCC/spectral/chroma features
│   ├── 03_train_model.py     # Train the neural network
│   ├── 04_evaluate_model.py  # Evaluate on the held-out test set
│   └── run_pipeline.py       # Runs all four steps in sequence
├── src/
│   ├── data/                 # Data loading & preprocessing utilities
│   ├── features/             # Feature extraction & config
│   ├── models/               # Model architecture & config
│   ├── inference/            # Predictor used by the web app
│   └── utils/                # Logging, metrics, visualization helpers
├── webapp/
│   ├── app.py                # Streamlit application
│   └── utils/                # Audio helpers for the app (waveform/spectrogram plots)
├── logs/training/            # TensorBoard training logs
├── quick_start.sh / .bat     # Automated environment setup (Linux/macOS & Windows)
└── requirements.txt
```

## Requirements

- Python 3.8+
- See [`requirements.txt`](requirements.txt) for full dependency list (TensorFlow, librosa, Streamlit, scikit-learn, etc.)

## Getting Started

### 1. Clone the repo and set up your environment

```bash
git clone https://github.com/Sidhesh795/AccentIdentifier.git
cd AccentIdentifier
```

Run the setup script, which creates a virtual environment and installs dependencies:

```bash
# Linux / macOS
./quick_start.sh

# Windows
quick_start.bat
```

Or set things up manually:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add your dataset

This project is built around the [Mozilla Common Voice](https://commonvoice.mozilla.org/) corpus. Download a dataset release and place it at the path configured in `configs/config.yaml` (by default `data/raw/<corpus-folder>/`).

### 3. Run the training pipeline

```bash
python scripts/run_pipeline.py
```

This runs preprocessing, feature extraction, model training, and evaluation in sequence. You can also run each stage individually:

```bash
python scripts/01_preprocess_data.py
python scripts/02_extract_features.py
python scripts/03_train_model.py
python scripts/04_evaluate_model.py
```

Training logs are written to `outputs/logs/`, and TensorBoard event files land in `logs/training/`. To monitor training live:

```bash
tensorboard --logdir logs/training
```

### 4. Launch the web app

```bash
streamlit run webapp/app.py
```

Upload an audio clip in the browser to get a predicted accent with a confidence score.

## Configuration

All key parameters are set in [`configs/config.yaml`](configs/config.yaml), including:

- **Data paths** — raw/processed/features directories
- **Audio settings** — sample rate, clip duration, number of MFCC coefficients
- **Model settings** — epochs, batch size, learning rate, train/val/test split sizes

Edit this file to point at your dataset or tune training behavior without touching code.

## Model Performance

The included checkpoints show validation accuracy improving over training, reaching **~80.6%** on the held-out validation split at the best-performing epoch. Checkpoints for every epoch are saved under `models/checkpoints/` so you can pick the best one or resume experimentation.

## Roadmap / Ideas for Contribution

- [ ] Add a `data/` `.gitignore`'d download script for the Common Voice corpus
- [ ] Export a lightweight/quantized model for faster inference
- [ ] Add unit tests for feature extraction and the inference pipeline
- [ ] Support batch prediction over a folder of audio files

