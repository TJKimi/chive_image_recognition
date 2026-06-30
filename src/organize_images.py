"""
Helper script to organize manually downloaded images.

This script helps organize images you've manually downloaded from Reddit
and prepares them for annotation and training.
"""

import shutil
import json
from pathlib import Path
from datetime import datetime
from typing import Optional

# Configuration
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
METADATA_FILE = DATA_DIR / "metadata.json"


def organize_images(source_dir: str, metadata: Optional[dict] = None):
    """
    Organize manually downloaded images into the project structure.

    Args:
        source_dir: Directory containing manually downloaded images
        metadata: Optional metadata dictionary to save
    """
    source_path = Path(source_dir)
    
    if not source_path.exists():
        print(f"Error: Source directory not found: {source_dir}")
        return

    # Create raw_images directory
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Find all image files
    image_extensions = [".jpg", ".jpeg", ".png", ".gif", ".JPG", ".JPEG", ".PNG", ".GIF"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(source_path.glob(f"*{ext}"))

    if not image_files:
        print(f"No image files found in {source_dir}")
        print(f"Looking for: {', '.join(image_extensions)}")
        return

    print(f"Found {len(image_files)} image(s) to organize...")

    # Copy images to raw_images directory
    copied_files = []
    for img_path in image_files:
        # Create unique filename if duplicate exists
        dest_path = RAW_IMAGES_DIR / img_path.name
        counter = 1
        while dest_path.exists():
            stem = img_path.stem
            suffix = img_path.suffix
            dest_path = RAW_IMAGES_DIR / f"{stem}_{counter}{suffix}"
            counter += 1

        shutil.copy2(img_path, dest_path)
        copied_files.append({
            "original_name": img_path.name,
            "saved_as": dest_path.name,
            "path": str(dest_path),
            "size_bytes": dest_path.stat().st_size,
            "added_date": datetime.now().isoformat(),
        })
        print(f"  Copied: {img_path.name} -> {dest_path.name}")

    # Create or update metadata
    if metadata is None:
        metadata = {
            "source": "manually_downloaded",
            "images": [],
            "total_images": 0,
            "last_updated": datetime.now().isoformat(),
        }

    metadata["images"].extend(copied_files)
    metadata["total_images"] = len(metadata["images"])
    metadata["last_updated"] = datetime.now().isoformat()

    # Save metadata
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✓ Organized {len(copied_files)} image(s)")
    print(f"✓ Images saved to: {RAW_IMAGES_DIR}")
    print(f"✓ Metadata saved to: {METADATA_FILE}")
    print(f"\nNext steps:")
    print(f"1. Run: python src/preprocess.py --preprocess")
    print(f"2. Annotate images in: {DATA_DIR / 'annotated' / 'images'}")
    print(f"3. Run: python src/preprocess.py --split")


def add_image_metadata(image_name: str, reddit_url: str = None, post_title: str = None, 
                       date_posted: str = None, comments: list = None):
    """
    Add metadata for a specific image (e.g., Reddit URL, comments pointing out issues).

    Args:
        image_name: Name of the image file
        reddit_url: URL of the Reddit post
        post_title: Title of the Reddit post
        date_posted: Date the post was made
        comments: List of comments that identified issues
    """
    # Load existing metadata
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r") as f:
            metadata = json.load(f)
    else:
        metadata = {"images": []}

    # Find the image in metadata
    image_data = None
    for img in metadata["images"]:
        if img.get("saved_as") == image_name or img.get("original_name") == image_name:
            image_data = img
            break

    if image_data is None:
        print(f"Warning: Image {image_name} not found in metadata")
        return

    # Update metadata
    if reddit_url:
        image_data["reddit_url"] = reddit_url
    if post_title:
        image_data["post_title"] = post_title
    if date_posted:
        image_data["date_posted"] = date_posted
    if comments:
        image_data["comments"] = comments
        image_data["has_issue_comments"] = len(comments) > 0

    # Save updated metadata
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Updated metadata for {image_name}")


def list_images():
    """List all organized images."""
    if not RAW_IMAGES_DIR.exists():
        print("No images found. Run organize_images() first.")
        return

    images = list(RAW_IMAGES_DIR.glob("*.[jJ][pP][gG]")) + \
             list(RAW_IMAGES_DIR.glob("*.[pP][nN][gG]")) + \
             list(RAW_IMAGES_DIR.glob("*.[gG][iI][fF]"))

    if not images:
        print("No images found in raw_images directory.")
        return

    print(f"Found {len(images)} image(s) in {RAW_IMAGES_DIR}:")
    for img in sorted(images):
        size_mb = img.stat().st_size / (1024 * 1024)
        print(f"  - {img.name} ({size_mb:.2f} MB)")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Organize manually downloaded Reddit images"
    )
    parser.add_argument(
        "--source",
        type=str,
        help="Directory containing manually downloaded images",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all organized images",
    )
    parser.add_argument(
        "--add-metadata",
        type=str,
        metavar="IMAGE_NAME",
        help="Add metadata for a specific image",
    )
    parser.add_argument(
        "--reddit-url",
        type=str,
        help="Reddit URL for the image (use with --add-metadata)",
    )
    parser.add_argument(
        "--post-title",
        type=str,
        help="Post title (use with --add-metadata)",
    )

    args = parser.parse_args()

    if args.list:
        list_images()
    elif args.add_metadata:
        add_image_metadata(
            args.add_metadata,
            reddit_url=args.reddit_url,
            post_title=args.post_title,
        )
    elif args.source:
        organize_images(args.source)
    else:
        print("Usage:")
        print("  python organize_images.py --source <directory>  # Organize images")
        print("  python organize_images.py --list                # List images")
        print("  python organize_images.py --add-metadata <image> --reddit-url <url>")
        print()
        print("Example:")
        print("  python organize_images.py --source ~/Downloads/chive_images")


if __name__ == "__main__":
    main()

