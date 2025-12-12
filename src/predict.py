"""
Inference Script for Chive Cut Detection

Runs trained YOLOv8 model on new images to detect irregular cuts.
Outputs annotated images with bounding boxes around detected irregularities.
"""

import argparse
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("Please install ultralytics: pip install ultralytics")
    exit(1)

# Configuration
MODELS_DIR = Path(__file__).parent.parent / "models"
DEFAULT_MODEL = MODELS_DIR / "chive_detector" / "weights" / "best.pt"
OUTPUT_DIR = Path(__file__).parent.parent / "output"

# Visualization settings
COLORS = {
    0: (0, 255, 0),    # Green for regular cuts
    1: (0, 0, 255),    # Red for irregular cuts
}
CLASS_NAMES = {
    0: "regular_cut",
    1: "irregular_cut",
}


def load_model(model_path: str = None) -> YOLO:
    """Load trained YOLO model."""
    if model_path is None:
        model_path = DEFAULT_MODEL

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Please train a model first: python train.py"
        )

    return YOLO(model_path)


def predict_image(
    model: YOLO,
    image_path: str,
    conf_threshold: float = 0.25,
    save_output: bool = True,
    show_regular: bool = False,
) -> dict:
    """
    Run inference on a single image.

    Args:
        model: Loaded YOLO model
        image_path: Path to input image
        conf_threshold: Confidence threshold for detections
        save_output: Whether to save annotated image
        show_regular: Whether to show regular cuts (or only irregular)

    Returns:
        Dictionary with detection results
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Run inference
    results = model(str(image_path), conf=conf_threshold)[0]

    # Parse results
    detections = []
    irregular_count = 0
    regular_count = 0

    for box in results.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

        detection = {
            "class_id": class_id,
            "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
            "confidence": confidence,
            "bbox": bbox,
        }
        detections.append(detection)

        if class_id == 1:  # irregular
            irregular_count += 1
        else:
            regular_count += 1

    # Create annotated image
    if save_output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        annotated = draw_detections(
            str(image_path), detections, show_regular=show_regular
        )
        output_path = OUTPUT_DIR / f"detected_{image_path.name}"
        cv2.imwrite(str(output_path), annotated)
        print(f"Saved annotated image: {output_path}")

    result = {
        "image": str(image_path),
        "detections": detections,
        "irregular_count": irregular_count,
        "regular_count": regular_count,
        "total_detections": len(detections),
    }

    return result


def draw_detections(
    image_path: str,
    detections: list,
    show_regular: bool = False,
) -> np.ndarray:
    """Draw bounding boxes on image."""
    image = cv2.imread(image_path)

    for det in detections:
        class_id = det["class_id"]

        # Skip regular cuts if not showing them
        if class_id == 0 and not show_regular:
            continue

        bbox = det["bbox"]
        conf = det["confidence"]
        class_name = det["class_name"]

        x1, y1, x2, y2 = map(int, bbox)
        color = COLORS.get(class_id, (255, 255, 255))

        # Draw box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        # Draw label
        label = f"{class_name}: {conf:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            image,
            (x1, y1 - label_size[1] - 10),
            (x1 + label_size[0], y1),
            color,
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

    return image


def analyze_batch(
    model: YOLO,
    image_dir: str,
    conf_threshold: float = 0.25,
) -> list:
    """Analyze all images in a directory."""
    image_dir = Path(image_dir)
    image_files = (
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
        + list(image_dir.glob("*.png"))
    )

    results = []
    total_irregular = 0

    for img_path in image_files:
        result = predict_image(model, str(img_path), conf_threshold)
        results.append(result)
        total_irregular += result["irregular_count"]

    print(f"\n=== Batch Analysis Summary ===")
    print(f"Images analyzed: {len(results)}")
    print(f"Total irregular cuts found: {total_irregular}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Detect irregular chive cuts")
    parser.add_argument(
        "--image",
        type=str,
        help="Path to image file",
    )
    parser.add_argument(
        "--dir",
        type=str,
        help="Path to directory of images",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to trained model",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--show-regular",
        action="store_true",
        help="Also show regular cuts in output",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save annotated images",
    )

    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.print_help()
        print("\nExample usage:")
        print("  python predict.py --image path/to/chive_image.jpg")
        print("  python predict.py --dir path/to/images/")
        return

    # Load model
    try:
        model = load_model(args.model)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    if args.image:
        result = predict_image(
            model,
            args.image,
            conf_threshold=args.conf,
            save_output=not args.no_save,
            show_regular=args.show_regular,
        )
        print(f"\n=== Detection Results ===")
        print(f"Image: {result['image']}")
        print(f"Regular cuts: {result['regular_count']}")
        print(f"Irregular cuts: {result['irregular_count']}")

        if result["irregular_count"] > 0:
            print("\nIrregular cuts detected! Check output image for locations.")

    elif args.dir:
        analyze_batch(model, args.dir, conf_threshold=args.conf)


if __name__ == "__main__":
    main()



