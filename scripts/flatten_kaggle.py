"""
Flatten the Kaggle Alzheimer's MRI Dataset.

The Kaggle zip extracts to a nested structure like:
    Alzheimer_s Dataset/
    ├── train/
    │   ├── NonDemented/
    │   ├── VeryMildDemented/
    │   ├── MildDemented/
    │   └── ModerateDemented/
    └── test/
        ├── NonDemented/
        ├── VeryMildDemented/
        ├── MildDemented/
        └── ModerateDemented/

This script merges train + test into a flat structure under data/raw/kaggle/:
    data/raw/kaggle/
    ├── NonDemented/
    ├── VeryMildDemented/
    ├── MildDemented/
    └── ModerateDemented/

Usage:
    python scripts/flatten_kaggle.py <path_to_extracted_zip>

Example:
    python scripts/flatten_kaggle.py "C:/Users/Kavi/Downloads/Alzheimer_s Dataset"
"""

import os
import sys
import shutil
from pathlib import Path
from collections import defaultdict

# Project root (one level up from scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw" / "kaggle"

EXPECTED_CLASSES = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_dataset_root(source: Path) -> Path:
    """
    Auto-detect the actual dataset root inside the extracted zip.

    Handles cases like:
        source/Alzheimer_s Dataset/train/...
        source/train/...
        source/NonDemented/...  (already flat)
    """
    # Case 1: source itself contains train/ or test/
    if (source / "train").is_dir() or (source / "test").is_dir():
        return source

    # Case 2: one level deeper (e.g., Alzheimer_s Dataset/)
    for child in source.iterdir():
        if child.is_dir():
            if (child / "train").is_dir() or (child / "test").is_dir():
                return child

    # Case 3: already flat — class folders directly present
    class_set = {c.lower() for c in EXPECTED_CLASSES}
    children = {c.name.lower() for c in source.iterdir() if c.is_dir()}
    if children & class_set:
        return source

    raise FileNotFoundError(
        f"Could not find train/test splits or class folders in: {source}\n"
        f"Contents: {[c.name for c in source.iterdir()]}"
    )


def flatten(source_path: str) -> None:
    """Flatten the Kaggle dataset into data/raw/kaggle/."""
    source = Path(source_path).resolve()
    if not source.is_dir():
        print(f"ERROR: Source directory does not exist: {source}")
        sys.exit(1)

    dataset_root = find_dataset_root(source)
    print(f"Detected dataset root: {dataset_root}")

    # Collect all splits (train, test, or root-level classes)
    splits = []
    for split_name in ("train", "test", "Train", "Test"):
        split_dir = dataset_root / split_name
        if split_dir.is_dir():
            splits.append(split_dir)

    # If no train/test found, treat dataset_root itself as the single split
    if not splits:
        splits = [dataset_root]

    # Ensure target directory exists
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    stats = defaultdict(int)
    skipped = 0

    for split_dir in splits:
        print(f"\nProcessing split: {split_dir.name}/")

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            class_name = class_dir.name
            target_class_dir = TARGET_DIR / class_name
            target_class_dir.mkdir(exist_ok=True)

            images = [
                f for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            ]

            for img in images:
                dest = target_class_dir / img.name

                # Handle duplicate filenames across train/test splits
                if dest.exists():
                    stem = img.stem
                    suffix = img.suffix
                    counter = 1
                    while dest.exists():
                        dest = target_class_dir / f"{stem}_{counter}{suffix}"
                        counter += 1

                shutil.copy2(img, dest)
                stats[class_name] += 1

            print(f"  {class_name}: {len(images)} images")

    # Summary
    print("\n" + "=" * 50)
    print("FLATTEN COMPLETE")
    print("=" * 50)
    print(f"Target directory: {TARGET_DIR}")
    total = 0
    for cls in sorted(stats):
        print(f"  {cls}: {stats[cls]} images")
        total += stats[cls]
    print(f"  TOTAL: {total} images")

    # Validate expected classes
    missing = set(EXPECTED_CLASSES) - set(stats.keys())
    if missing:
        print(f"\n⚠ WARNING: Missing expected classes: {missing}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print("ERROR: Please provide the path to the extracted Kaggle dataset.")
        print('Example: python scripts/flatten_kaggle.py "C:/Users/Kavi/Downloads/Alzheimer_s Dataset"')
        sys.exit(1)

    flatten(sys.argv[1])
