# CPF NPK Granule Detection — Proof of Concept

A computer vision system for automated detection, classification, and counting of NPK (Nitrogen, Phosphorus, Potassium) fertilizer granules on a conveyor belt, using YOLOv8 instance segmentation.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Usage](#usage)
  - [Single Image Analysis](#single-image-analysis)
  - [Video Stream Analysis](#video-stream-analysis)
- [Configuration](#configuration)
- [Output](#output)
- [Model](#model)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)

---

## Overview

This project is a Proof of Concept (PoC) developed for CPF to automate quality inspection of fertilizer granules moving on a conveyor belt. The system uses a custom-trained YOLOv8 segmentation model (`npksensev2.pt`) to:

1. Detect individual granules in real time
2. Classify each granule by nutrient type: **N** (Nitrogen), **K** (Potassium), **P** (Phosphorus)
3. Sub-classify Nitrogen granules by relative size: **N_large** vs. **N_small**
4. Count granules crossing a virtual line on the conveyor
5. Compute NPK composition ratios for quality assurance

---

## Features

| Feature | Script |
|---|---|
| Single-image granule detection and classification | `npk_analyze.py` |
| Granule size histogram generation | `npk_analyze.py` |
| Video processing with frame-by-frame detection | `continue.py` |
| Multi-object tracking across frames | `continue.py` |
| Interactive ROI (Region of Interest) polygon selector | `continue.py` |
| Counting line for granule throughput counting | `continue.py` |
| Real-time HUD with live statistics | `continue.py` |
| Adaptive N granule size classification (relative median) | Both |

---

## Architecture

```
Input (Image / Video)
        │
        ▼
 YOLOv8 Segmentation Model (npksensev2.pt)
        │
        ▼
 Detection Results
 (bounding boxes + instance masks + class labels)
        │
        ├─── ROI Filtering (video only)
        │
        ├─── N Granule Size Classification
        │      median area × 1.4 threshold
        │      → N_large or N_small
        │
        ├─── Centroid Tracking (video only)
        │      nearest-neighbour matching across frames
        │
        ├─── Line Crossing Counter (video only)
        │
        └─── Output
               ├── Annotated image / video
               ├── Size histogram (image mode)
               └── Console statistics
```

---

## Installation

### Prerequisites

- Python 3.10+
- Git

### Steps

```bash
# Clone the repository
git clone https://github.com/Thadzy/CPF-PoC.git
cd CPF-PoC

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows

# Install dependencies
pip install ultralytics opencv-python numpy matplotlib scipy
```

> The pre-trained model file `npksensev2.pt` must be present in the project root. It is tracked via Git LFS or provided separately.

---

## Usage

### Single Image Analysis

Analyse a single frame to detect granules, produce an annotated image, and generate a size histogram.

```bash
python npk_analyze.py
```

Edit the configuration block at the top of `npk_analyze.py` to point to your input image:

```python
MODEL_PATH      = "npksensev2.pt"
IMAGE_PATH      = "your_image.jpg"
OUTPUT_PATH     = "result.jpg"
HISTOGRAM_PATH  = "histogram.png"
RELATIVE_RATIO  = 1.4               # N_large threshold multiplier
```

**Console output example:**

```
Detected granules:
  N_large : 12   avg area: 2134 px²
  N_small : 8    avg area: 980  px²
  K       : 23
  P       : 5

NPK Ratio — N: 41.7%  K: 47.9%  P: 10.4%
```

---

### Video Stream Analysis

Process a full video file with tracking, line counting, and an annotated output video.

```bash
python continue.py
```

Edit the configuration block at the top of `continue.py`:

```python
MODEL_PATH      = "npksensev2.pt"
VIDEO_PATH      = "your_video.mp4"
OUTPUT_PATH     = "result_video.mp4"
BASE_CONF       = 0.5
SKIP_FRAMES     = 2                 # Run inference every N frames
LINE_Y_RATIO    = 0.5               # Counting line at 50% frame height
RELATIVE_RATIO  = 1.4               # N_large threshold multiplier
```

**ROI Selection:**
When the script starts, an interactive window opens on the first frame. Click to define the conveyor belt boundary polygon, then press `Enter` to confirm or `Esc` to skip (uses full frame).

---

## Configuration

### Per-class Confidence Thresholds (`continue.py`)

```python
CLASS_CONF = {
    "N": 0.50,
    "K": 0.50,
    "P": 0.80,   # Higher threshold — P granules are visually similar to N
}
```

### Tracking Parameters

| Parameter | Default | Description |
|---|---|---|
| `MAX_TRACK_DIST` | `80` px | Maximum centroid distance for frame-to-frame matching |
| `ROI_PADDING` | `30` px | Dilation buffer around ROI polygon |
| `ROI_MIN_OVERLAP` | `0.3` | Minimum bounding box / ROI overlap ratio to include a detection |
| `SKIP_FRAMES` | `2` | Run inference every N frames to reduce CPU/GPU load |

---

## Output

### Annotated Image (`npk_analyze.py`)

- Instance segmentation masks overlaid with colour coding
- Bounding boxes with class labels and confidence scores
- Legend panel

### Size Histogram (`npk_analyze.py`)

- Bar chart of mask area distribution
- Vertical line marking the N_large / N_small threshold

### Annotated Video (`continue.py`)

- ROI boundary polygon (green)
- Counting line (yellow)
- Colour-coded detection masks per class
- Bounding box labels with confidence
- On-screen HUD showing:
  - Per-class counts (cumulative)
  - N/(N+K) ratio
  - Current frame index

### Colour Scheme

| Class | Colour | BGR Value |
|---|---|---|
| N_large | Red | `(0, 0, 255)` |
| N_small | Magenta | `(255, 0, 255)` |
| K | Orange | `(255, 80, 0)` |
| P | Yellow-Orange | `(0, 165, 255)` |

---

## Model

| Property | Value |
|---|---|
| File | `npksensev2.pt` |
| Architecture | YOLOv8 (instance segmentation) |
| Classes | N, K, P |
| File size | ~45 MB |
| Format | PyTorch (`.pt`) |

The model was trained on a custom dataset of NPK fertilizer granule images captured under conveyor belt conditions.

### Adaptive N Granule Classification

Rather than using a fixed pixel-area threshold, the system computes the **median mask area** of all detected N granules in the current frame (or calibration phase for video), then sets:

```
threshold = median_N_area × RELATIVE_RATIO   (default 1.4)
```

Granules at or above the threshold are labelled **N_large**; those below are **N_small**. This makes the classifier robust to changes in camera height, zoom, or batch granule size.

---

## Project Structure

```
CPF-PoC/
├── npk_analyze.py       # Single-image analysis
├── continue.py          # Video analysis with tracking & counting
├── npksensev2.pt        # Pre-trained YOLOv8 segmentation model
└── README.md
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `ultralytics` | YOLOv8 model loading and inference |
| `opencv-python` | Image/video I/O, drawing, GUI |
| `numpy` | Array operations, mask processing |
| `matplotlib` | Histogram visualisation |
| `torch` / `torchvision` | PyTorch backend for model inference |
| `scipy` | Scientific utilities |

Install all at once:

```bash
pip install ultralytics opencv-python numpy matplotlib scipy
```

---

## License

This project is a proprietary Proof of Concept developed for internal evaluation. All rights reserved.
