<div align="center">
  <h1>🚁 AerialVision</h1>
  <p><strong>A Real-Time Aerial Object Detection, Tracking, and Kinematics Platform</strong></p>

  <a href="https://huggingface.co/datasets/srikarannn/AerialVision-Dataset">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-orange" alt="Hugging Face Dataset">
  </a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-red.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</div>

---

## 📖 Overview

**AerialVision** is an end-to-end computer vision pipeline designed for unconstrained aerial airspace. It provides state-of-the-art accuracy for detecting and tracking generic aerial targets (drones, UAVs, etc.) across extreme scale variations, ranging from massive foreground targets to sub-500 pixel distant targets.

### 🌟 Core Capabilities
- **Advanced Detection Architecture**: Powered by a unified **Swin Transformer (Tiny)** backbone combined with **Faster R-CNN**.
- **Small Target Recovery**: Implements **SAHI (Slicing Aided Hyper Inference)** with Soft-NMS, enabling extreme sub-pixel level target identification in high-resolution video.
- **Robust Tracking & Stabilization**: Integrates **DeepSORT** combined with a custom-engineered **Adaptive EMA (Exponential Moving Average)** spatial stabilizer, reducing bounding-box jitter by 69% in turbulent trajectories.
- **Real-Time Kinematics**: Computes real-time target velocity and acceleration profiles.
- **Unified Aerial Class**: Trained aggressively to detect generic `Aerial Object`s, abstracting away complex subclass variations (e.g., specific drone vs. specific bird) for general airspace intrusion monitoring.

---

## 🚀 Getting Started

Getting started with AerialVision on a new machine is incredibly easy. We have provided automated setup scripts that create virtual environments, install dependencies, and prepare the project.

### 1. Clone the Repository
```bash
git clone https://github.com/Sriikaran/AerialVision.git
cd AerialVision
```

### 2. Run the Setup Script
For **Windows**, simply double-click or run:
```cmd
setup.bat
```

For **Linux/macOS**, run:
```bash
chmod +x setup.sh
./setup.sh
```

These scripts will:
1. Create an isolated Python virtual environment (`venv`).
2. Install all necessary dependencies from `requirements.txt`.
3. Inform you on how to fetch the dataset.

---

## 💾 Dataset Download (Hugging Face)

Our massive ~12GB master dataset, containing 43,000+ curated aerial images and 59,000+ annotations, is hosted publicly on Hugging Face. 

You can download it seamlessly using the Hugging Face CLI (which is automatically installed by our setup scripts).

```bash
huggingface-cli download srikarannn/AerialVision-Dataset --local-dir data/master_dataset --repo-type dataset
```
*Note: Make sure you unzip the archives inside `data/master_dataset` after downloading.*

---

## 💻 Running Inference

Once your environment is set up and activated, you can run inference on videos or streams!

**Run inference on a local video:**
```bash
python main.py --input path/to/video.mp4 --config configs/custom_faster_rcnn_swin.py
```

**Run inference directly on a YouTube video stream:**
```bash
python run_video_swin.py --url "https://youtube.com/watch?v=..."
```

*(By default, this will render a live preview window. If you are on a headless server, append `--no-display`).*

---

## 🏗 System Architecture

The pipeline follows a highly modular, decoupled architecture:
1. **Source / Frame Ingestion**: Grabs frames via OpenCV or `yt-dlp`.
2. **Slicer / SAHI Module**: Chips 4K/1080p frames into overlapping $512 \times 512$ patches.
3. **Detection Head**: Swin-T + Faster R-CNN processes patches; results are merged via Soft-NMS.
4. **Temporal Gate & DeepSORT Tracker**: Drops spurious single-frame detections; aligns track IDs over time.
5. **EMA Stabilizer Module**: Dampens jitter via an adaptive, velocity-aware EMA mathematical filter.
6. **Renderer**: Overlays final smoothed bounding boxes, ID tags, confidence scores, and kinematic telemetry.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
