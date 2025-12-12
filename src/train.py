"""
YOLOv8 Training Pipeline for Chive Cut Detection

Trains a YOLOv8 model to detect regular and irregular chive cuts.
Uses transfer learning from COCO-pretrained weights.
"""

import argparse
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("Please install ultralytics: pip install ultralytics")
    exit(1)

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent.parent / "models"
DATASET_YAML = DATA_DIR / "dataset.yaml"

# Default training parameters
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 16
DEFAULT_IMG_SIZE = 640
DEFAULT_MODEL = "yolov8n.pt"  # nano model, good for starting


def train(
    model_name: str = DEFAULT_MODEL,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    img_size: int = DEFAULT_IMG_SIZE,
    resume: bool = False,
):
    """
    Train YOLOv8 model on chive dataset.

    Args:
        model_name: Base model to use (yolov8n.pt, yolov8s.pt, etc.)
        epochs: Number of training epochs
        batch_size: Batch size for training
        img_size: Image size for training
        resume: Resume from last checkpoint
    """
    # Ensure directories exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Check for dataset config
    if not DATASET_YAML.exists():
        print(f"Dataset config not found: {DATASET_YAML}")
        print("Run: python preprocess.py --yaml")
        return

    # Check for training data
    train_images = DATA_DIR / "train" / "images"
    if not train_images.exists() or not list(train_images.glob("*")):
        print("No training images found.")
        print("Please:")
        print("1. Annotate images in data/annotated/")
        print("2. Run: python preprocess.py --split")
        return

    print(f"Loading model: {model_name}")
    model = YOLO(model_name)

    print(f"\nStarting training...")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    print(f"  Dataset: {DATASET_YAML}")

    # Train the model
    results = model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        project=str(MODELS_DIR),
        name="chive_detector",
        exist_ok=True,
        resume=resume,
        # Training optimizations
        patience=20,  # Early stopping patience
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        plots=True,  # Generate training plots
        # Augmentation (YOLOv8 has built-in augmentation)
        hsv_h=0.015,  # Hue augmentation
        hsv_s=0.7,    # Saturation augmentation
        hsv_v=0.4,    # Value augmentation
        degrees=10,   # Rotation augmentation
        translate=0.1,
        scale=0.5,
        flipud=0.5,   # Vertical flip
        fliplr=0.5,   # Horizontal flip
        mosaic=1.0,   # Mosaic augmentation
    )

    print(f"\nTraining complete!")
    print(f"Best model saved to: {MODELS_DIR}/chive_detector/weights/best.pt")

    return results


def validate(model_path: str = None):
    """Validate model on test set."""
    if model_path is None:
        model_path = MODELS_DIR / "chive_detector" / "weights" / "best.pt"

    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        print("Please train a model first: python train.py")
        return

    model = YOLO(model_path)

    print(f"Validating model: {model_path}")
    results = model.val(data=str(DATASET_YAML), split="test")

    print(f"\nValidation Results:")
    print(f"  mAP50: {results.box.map50:.4f}")
    print(f"  mAP50-95: {results.box.map:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 chive detector")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Base model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_IMG_SIZE,
        help=f"Image size (default: {DEFAULT_IMG_SIZE})",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation on test set",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to model for validation",
    )

    args = parser.parse_args()

    if args.validate:
        validate(args.model_path)
    else:
        train(
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.size,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()



