# 🧠 EAV-Project (EEG-Audio-Video Emotion Recognition)

A high-performance Multimodal Machine Learning Pipeline designed to interpret human emotions (Sadness vs. Happiness) by synchronizing brainwave telemetry, visual facial geometry, and verbal audio frequency analysis.

This repository features an Apple Silicon Native, PyTorch-based neural network leveraging **Cross-Sensory Bidirectional Long Short-Term Memory (LSTM)** sequence tracking and **Self-Attention** modules to mathematically model the progression of human expression over a 5-second window.

![Accuracy Matrix](docs/images/classification_metrics.png)

---

## 🗂️ Project Structure

*   `src/data/`: Contains the data-loading engines pipeline (EEG, Vision, and Audio loaders) built to serialize continuous streams of multi-sensory data directly into standard PyTorch `DataLoader` objects.
*   `src/models/`: Houses the mathematical architecture classes, including `multimodal_model.py` which defines the exact topological configuration.
*   `src/scripts/`: Features the active processing loops `train_multimodal.py` and `evaluate_model.py`.
*   `docs/images/`: Automatically generated visualizations charting Confusion Matrices, Precision Metrics, and ROC/AUC scores.
*   `best_multimodal_model.pth`: The ultra-lightweight (1.6 MB) actively trained Neural Network weights!

---

## ⚙️ Model Architecture & Topology

To prevent standard frame "signal blurring," this framework structurally ignores simplistic Global Pool averaging and instead opts to model sequential states. 

The architecture is explicitly defined as a **Late-Fusion Tri-Branch Network** with parallel expert pathways.

### 1. The Brainwave Expert (EEG Branch)
*   **Input Dimension:** `(Batch, Channels=30, Time=500)`
*   **Spatial Feature Extraction:** Two massive `Conv1D` spatial filters pass longitudinally across the 30 sensors to isolate localized brain spikes, halving spatial noise via `MaxPool1D`.
*   **Temporal Memory (`LSTM`):** Extracted states pass into a `Bidirectional LSTM` tracking `64` internal dimensions, analyzing the brainwaves forward and chronologically in reverse `(out_dim=128)`.
*   **Temporal Focus (`SelfAttention`):** Computationally isolates millisecond-exact points of emotional climax, mathematically ignoring dormant "baseline" brainplateaus.
*   **Vector Return:** Linear projection to `(128)`.

### 2. The Vocal Expert (Audio Branch)
*   **Input Dimension:** `(Batch, 80000)` raw Hz waveform.
*   **Heat-mapping:** Synthesizes `torchaudio.MelSpectrogram` images (`64 n_mels`). Uses an Apple Silicon MPS fallback override to push FFT limits perfectly via CPU routing.
*   **Convolution Integration:** Analyzes the spectrogram through `16->32->64` Convolutional layers exactly like a static photograph.
*   **Chronological Tracking (`LSTM`):** Reshapes the topological axes algorithmically (`B, Time, 64`) to preserve chronological continuity, feeding the acoustic shifts into a `Bidirectional LSTM`.
*   **Temporal Focus (`SelfAttention`):** Scales highest mathematical weight to precise changes in pitch and acoustic wavering.
*   **Vector Return:** Linear projection to `(128)`.

### 3. The Visual Expert (Video Branch)
*   **Input Dimension:** `(Batch, Frames=25, Channels=3, H=56, W=56)`
*   **Feature Tracing:** Uses a lightweight custom sequence `Conv2D` filter across every solitary facial frame simultaneously. 
*   **Chronological Tracking (`LSTM`):** Fuses the translated visual grids `(B, 25, 64)` sequentially into a `Bidirectional LSTM`. The network interprets *the progression of a smile/frown over 25 frames*, rather than attempting to statically decode an average pixel pool.
*   **Temporal Focus (`SelfAttention`):** Automatically locates the specific sequence frame representing the maximum arc of a smile or expression.
*   **Vector Return:** Linear projection to `(128)`.

### 🏁 Late Fusion & Classification Console
Outputs from all three expert mechanisms are flattened and concatenated to form a single master array `(128 + 128 + 128 = 384)`.
This fusion array runs through a dense, volatile `3-Layer MLP` protected heavily by Dropout functions (`0.5`, `0.3`) to aggressively prevent memorization vectors. 

The final `num_classes=2` calculation mathematically determines if the network evaluates the synchronized brain, face, and audio combination as 0 (Sad) or 1 (Happy).

---

## 🚀 Quickstart Guide

**1. Set up your Virtual Environment**
Ensure the project remains totally isolated on your machine:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="."
```

*(Note: If you have active Zenodo data arrays structured into individual subject folders, place them directly inside a `/data` folder at the root directory! This folder is explicitly .gitignored!)*

**2. Evaluate The Pre-Trained Math**
Assuming `best_multimodal_model.pth` exists in your root folder:
```bash
python3 src/scripts/evaluate_model.py
```
*(Check `/docs/images` afterward to dynamically view the charting parameters generated from this session!)*

**3. Completely Retrain Network Array**
To begin a localized epoch cascade over your datasets:
```bash
python3 src/scripts/train_multimodal.py
```

**4. View Direct System Tensor Topology**
To view the microscopic breakdown and sequence parameter sizes line-by-line of the entire Neural Network:
```bash
python3 src/scripts/print_architecture.py
```
