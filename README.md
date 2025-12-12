# Chive Cut Irregularity Detection

An image recognition system to detect irregularly cut chives from Reddit user u/F1exican's daily posts.

## Overview

This project uses YOLOv8 object detection to identify inconsistent or irregular chive cuts, trained on community-labeled data from Reddit.

## Project Structure

```
chive_image_recognition/
├── src/
│   ├── scraper.py       # Reddit data collection
│   ├── preprocess.py    # Image preprocessing
│   ├── train.py         # Model training
│   └── predict.py       # Inference on new images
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

2. Create a Reddit API application at https://www.reddit.com/prefs/apps
3. Copy `.env.example` to `.env` and fill in your credentials
4. Create virtual environment and install dependencies:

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

### 1. Scrape Reddit Data

```bash
python src/scraper.py
```

### 2. Annotate Images

Use LabelImg or Roboflow to annotate images in `data/raw_images/`, save labels to `data/annotated/labels/`

### 3. Train Model

```bash
python src/train.py
```

### 4. Run Inference

```bash
python src/predict.py --image path/to/image.jpg
```

## Model

Uses YOLOv8 with transfer learning from COCO-pretrained weights. The model detects two classes:
- `regular_cut`: Properly sized chive pieces
- `irregular_cut`: Inconsistent or improperly sized pieces

## License

MIT

