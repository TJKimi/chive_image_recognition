# Chive Cut Irregularity Detection

An image recognition system to detect irregularly cut chives from Reddit user u/F1exican's daily posts.

## Overview

This project uses YOLOv8 object detection to identify inconsistent or irregular chive cuts, trained on community-labeled data from Reddit.

## Project Structure

```
chive_image_recognition/
├── src/
│   ├── scraper.py         # Reddit data collection (optional, may have API restrictions)
│   ├── organize_images.py # Organize manually downloaded images
│   ├── preprocess.py      # Image preprocessing
│   ├── train.py           # Model training
│   └── predict.py         # Inference on new images
├── data/
│   ├── raw_images/      # Original downloads
│   ├── annotated/       # Labeled data
│   ├── train/
│   ├── val/
│   └── test/
├── models/              # Saved model weights
└── notebooks/           # Exploration & learning
```

## Setup

1. Install `uv` if you haven't already:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Or with pip: `pip install uv`

2. Create virtual environment and install dependencies:

```bash
# Create virtual environment
uv venv

# Activate virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies using uv
uv pip install -r requirements.txt
```

Or using `pyproject.toml`:
```bash
uv venv
source .venv/bin/activate
uv sync
```

## Usage

### 1. Download Images

**Option A: Manual Download (Recommended)**
1. Manually download images from u/F1exican's Reddit posts
2. Save them to a folder (e.g., `~/Downloads/chive_images`)
3. Organize them into the project:

```bash
python src/organize_images.py --source ~/Downloads/chive_images
```

**Option B: Reddit API Scraper (May have restrictions)**
```bash
python src/scraper.py
```
Note: Reddit API may have rate limits or restrictions. Manual download is recommended.

### 2. Preprocess Images

```bash
python src/preprocess.py --preprocess
```

This resizes images to a consistent size and prepares them for annotation.

### 3. Annotate Images

Use LabelImg or Roboflow to annotate images in `data/annotated/images/`, save labels (YOLO format) to `data/annotated/labels/`

**Labeling Guidelines:**
- Class 0: `regular_cut` - Properly sized, consistent chive pieces
- Class 1: `irregular_cut` - Inconsistent, too large, or improperly cut pieces

After annotating, split the dataset:
```bash
python src/preprocess.py --split
python src/preprocess.py --yaml
```

### 4. Train Model

```bash
python src/train.py
```

### 5. Run Inference

```bash
python src/predict.py --image path/to/image.jpg
```

## Model

Uses YOLOv8 with transfer learning from COCO-pretrained weights. The model detects two classes:
- `regular_cut`: Properly sized chive pieces
- `irregular_cut`: Inconsistent or improperly sized pieces

## License

MIT

