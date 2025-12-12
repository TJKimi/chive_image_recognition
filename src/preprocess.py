"""
Image Preprocessing and Data Preparation

Prepares images for training by:
- Resizing to consistent dimensions
- Splitting into train/val/test sets
- Applying data augmentation
"""

import os
import json
import shutil
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

try:
    import albumentations as A
except ImportError:
    print("Please install albumentations: pip install albumentations")
    A = None

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
ANNOTATED_DIR = DATA_DIR / "annotated"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

# Default image size for YOLOv8
DEFAULT_IMG_SIZE = 640


def get_augmentation_pipeline() -> Optional[A.Compose]:
    """Create augmentation pipeline for training data."""
    if A is None:
        return None

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
    )


def resize_image(
    image: np.ndarray, target_size: int = DEFAULT_IMG_SIZE
) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio.
    Pads with black to reach target size.
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Create square canvas and center the image
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    return canvas


def adjust_bbox_for_resize(
    bbox: list, orig_h: int, orig_w: int, target_size: int = DEFAULT_IMG_SIZE
) -> list:
    """
    Adjust YOLO format bounding box for resized/padded image.

    YOLO format: [x_center, y_center, width, height] (normalized 0-1)
    """
    scale = target_size / max(orig_h, orig_w)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    x_offset = (target_size - new_w) / 2 / target_size
    y_offset = (target_size - new_h) / 2 / target_size

    x_center, y_center, w, h = bbox

    # Scale and offset
    new_x = x_center * (new_w / target_size) + x_offset
    new_y = y_center * (new_h / target_size) + y_offset
    new_w_bbox = w * (new_w / target_size)
    new_h_bbox = h * (new_h / target_size)

    return [new_x, new_y, new_w_bbox, new_h_bbox]


def load_yolo_labels(label_path: Path) -> list[tuple[int, list]]:
    """Load YOLO format labels from file."""
    labels = []
    if label_path.exists():
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    bbox = [float(x) for x in parts[1:5]]
                    labels.append((class_id, bbox))
    return labels


def save_yolo_labels(labels: list[tuple[int, list]], label_path: Path):
    """Save labels in YOLO format."""
    with open(label_path, "w") as f:
        for class_id, bbox in labels:
            f.write(f"{class_id} {' '.join(f'{x:.6f}' for x in bbox)}\n")


def split_dataset(
    images_dir: Path,
    labels_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    """
    Split annotated dataset into train/val/test sets.

    Creates YOLO-compatible directory structure:
    - train/images/, train/labels/
    - val/images/, val/labels/
    - test/images/, test/labels/
    """
    random.seed(seed)

    # Get all annotated images (those with corresponding label files)
    image_files = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        for img_path in images_dir.glob(ext):
            label_path = labels_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                image_files.append(img_path)

    if not image_files:
        print("No annotated images found. Please annotate images first.")
        print(f"Images should be in: {images_dir}")
        print(f"Labels should be in: {labels_dir}")
        return

    # Shuffle and split
    random.shuffle(image_files)
    n = len(image_files)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    splits = {
        "train": image_files[:train_end],
        "val": image_files[train_end:val_end],
        "test": image_files[val_end:],
    }

    # Create directories and copy files
    for split_name, files in splits.items():
        split_dir = DATA_DIR / split_name
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(files, desc=f"Creating {split_name} set"):
            # Copy image
            shutil.copy(img_path, img_dir / img_path.name)

            # Copy label
            label_path = labels_dir / f"{img_path.stem}.txt"
            shutil.copy(label_path, lbl_dir / f"{img_path.stem}.txt")

    print(f"\nDataset split complete:")
    print(f"  Train: {len(splits['train'])} images")
    print(f"  Val: {len(splits['val'])} images")
    print(f"  Test: {len(splits['test'])} images")


def preprocess_raw_images(target_size: int = DEFAULT_IMG_SIZE):
    """
    Preprocess all raw images:
    - Resize to target size
    - Save to annotated/images for labeling
    """
    output_dir = ANNOTATED_DIR / "images"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = list(RAW_IMAGES_DIR.glob("*.[jJ][pP][gG]")) + \
                  list(RAW_IMAGES_DIR.glob("*.[pP][nN][gG]"))

    print(f"Preprocessing {len(image_files)} images...")

    for img_path in tqdm(image_files):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: Could not read {img_path}")
            continue

        # Resize
        resized = resize_image(image, target_size)

        # Save
        output_path = output_dir / f"{img_path.stem}.jpg"
        cv2.imwrite(str(output_path), resized)

    print(f"Preprocessed images saved to: {output_dir}")
    print(f"\nNext steps:")
    print(f"1. Use LabelImg or Roboflow to annotate images in {output_dir}")
    print(f"2. Save labels (YOLO format) to {ANNOTATED_DIR / 'labels'}")
    print(f"3. Run: python preprocess.py --split")


def create_dataset_yaml():
    """Create YOLO dataset configuration file."""
    yaml_content = f"""# Chive Cut Detection Dataset
path: {DATA_DIR.absolute()}
train: train/images
val: val/images
test: test/images

# Classes
names:
  0: regular_cut
  1: irregular_cut

# Number of classes
nc: 2
"""
    yaml_path = DATA_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"Created dataset config: {yaml_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess chive images for training")
    parser.add_argument(
        "--preprocess", action="store_true", help="Preprocess raw images"
    )
    parser.add_argument(
        "--split", action="store_true", help="Split dataset into train/val/test"
    )
    parser.add_argument(
        "--size", type=int, default=DEFAULT_IMG_SIZE, help="Target image size"
    )
    parser.add_argument(
        "--yaml", action="store_true", help="Create dataset.yaml config"
    )
    args = parser.parse_args()

    if args.preprocess:
        preprocess_raw_images(args.size)

    if args.split:
        split_dataset(
            ANNOTATED_DIR / "images",
            ANNOTATED_DIR / "labels",
        )

    if args.yaml:
        create_dataset_yaml()

    if not any([args.preprocess, args.split, args.yaml]):
        print("Usage:")
        print("  python preprocess.py --preprocess  # Resize raw images")
        print("  python preprocess.py --split       # Split into train/val/test")
        print("  python preprocess.py --yaml        # Create dataset.yaml")


if __name__ == "__main__":
    main()



