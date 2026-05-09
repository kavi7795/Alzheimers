"""
01 - Data Exploration (Notebook equivalent — executable script)
================================================================
Visual exploration of the Alzheimer's MRI dataset.
Generates all the plots that 01_data_exploration.ipynb would produce.
"""

import os, sys, random, time
import numpy as np
from pathlib import Path
from collections import Counter
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES, NUM_CLASSES, RAW_DATA_DIR,
    IMAGE_SIZE, PIXEL_MEAN, PIXEL_STD, RANDOM_SEED,
    BATCH_SIZE, TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
)
from src.dataset import (
    load_dataset_from_directory, create_data_splits,
    get_train_transforms, get_val_transforms,
)
from src.utils import set_seed, plot_class_distribution

PLOTS = PROJECT_ROOT / "results" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

set_seed(RANDOM_SEED)

BG = "#0f0f1a"; CARD = "#1a1a2e"; TXT = "#e0e0e0"
ACCENT = ["#2ecc71", "#f39c12", "#e74c3c", "#8e44ad"]

def header(msg):
    print(f"\n{'='*60}\n  {msg}\n{'='*60}")


# ── 1. Dataset Overview ──────────────────────────────────────
header("1. Dataset Overview")
image_paths, labels = load_dataset_from_directory()
total = len(image_paths)
counts = Counter(labels)
for i, cls in enumerate(CLASS_NAMES):
    c = counts.get(i, 0)
    print(f"  {cls:25s}: {c:>6} ({c/total*100:.1f}%)")
print(f"  {'TOTAL':25s}: {total:>6}")

# ── 2. Class Distribution Plot ────────────────────────────────
header("2. Class Distribution")
plot_class_distribution(labels, save_path=str(PLOTS / "exploration_class_dist.png"),
                        title="Alzheimer's MRI — Class Distribution")
print("  Saved: exploration_class_dist.png")

# ── 3. Sample Grid — 8 images per class ──────────────────────
header("3. Sample MRI Grid (8 per class)")
fig, axes = plt.subplots(4, 8, figsize=(24, 13), facecolor=BG)
fig.suptitle("Sample MRI Brain Scans by Dementia Class",
             fontsize=20, fontweight="bold", color=TXT, y=0.98)

for row, cls_idx in enumerate(range(NUM_CLASSES)):
    cls_paths = [image_paths[i] for i, l in enumerate(labels) if l == cls_idx]
    samples = random.sample(cls_paths, min(8, len(cls_paths)))
    for col in range(8):
        ax = axes[row][col]
        ax.set_facecolor(CARD)
        if col < len(samples):
            img = Image.open(samples[col]).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
            ax.imshow(np.array(img), cmap="gray")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(ACCENT[row]); sp.set_linewidth(2)
        if col == 0:
            ax.set_ylabel(CLASS_NAMES[cls_idx], fontsize=11, fontweight="bold",
                          color=ACCENT[row], rotation=90, labelpad=10)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS / "exploration_sample_grid.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: exploration_sample_grid.png")

# ── 4. Image Resolution Analysis ─────────────────────────────
header("4. Image Resolution & File Size Analysis")
sample_n = min(500, total)
sample_idxs = random.sample(range(total), sample_n)
widths, heights, file_sizes = [], [], []

for i in sample_idxs:
    img = Image.open(image_paths[i])
    w, h = img.size
    widths.append(w); heights.append(h)
    file_sizes.append(os.path.getsize(image_paths[i]) / 1024)

print(f"  Resolutions found: {Counter(zip(widths, heights)).most_common(5)}")
print(f"  File size: {np.mean(file_sizes):.1f} KB avg, [{min(file_sizes):.0f}, {max(file_sizes):.0f}] KB range")

fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=BG)
fig.suptitle("Image Properties Analysis", fontsize=16, fontweight="bold", color=TXT, y=1.02)

ax = axes[0]; ax.set_facecolor(CARD)
ax.hist(widths, bins=20, color="#3498db", edgecolor="white", alpha=0.8)
ax.set_title("Width Distribution", fontsize=13, color=TXT); ax.set_xlabel("Pixels", color=TXT)
ax.tick_params(colors=TXT); ax.spines[["top","right"]].set_visible(False); ax.spines[["bottom","left"]].set_color("#444")

ax = axes[1]; ax.set_facecolor(CARD)
ax.hist(heights, bins=20, color="#e74c3c", edgecolor="white", alpha=0.8)
ax.set_title("Height Distribution", fontsize=13, color=TXT); ax.set_xlabel("Pixels", color=TXT)
ax.tick_params(colors=TXT); ax.spines[["top","right"]].set_visible(False); ax.spines[["bottom","left"]].set_color("#444")

ax = axes[2]; ax.set_facecolor(CARD)
ax.hist(file_sizes, bins=30, color="#2ecc71", edgecolor="white", alpha=0.8)
ax.set_title("File Size Distribution", fontsize=13, color=TXT); ax.set_xlabel("KB", color=TXT)
ax.tick_params(colors=TXT); ax.spines[["top","right"]].set_visible(False); ax.spines[["bottom","left"]].set_color("#444")

plt.tight_layout(); fig.savefig(PLOTS / "exploration_image_properties.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: exploration_image_properties.png")

# ── 5. Mean Image per Class ──────────────────────────────────
header("5. Mean Image per Class")
fig, axes = plt.subplots(1, 4, figsize=(20, 5.5), facecolor=BG)
fig.suptitle("Average Brain MRI by Dementia Stage", fontsize=18, fontweight="bold", color=TXT, y=1.02)

for idx in range(NUM_CLASSES):
    ax = axes[idx]; ax.set_facecolor(CARD)
    cls_paths = [image_paths[i] for i, l in enumerate(labels) if l == idx]
    sample = random.sample(cls_paths, min(200, len(cls_paths)))
    mean_img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float64)
    for p in sample:
        mean_img += np.array(Image.open(p).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float64)
    mean_img = (mean_img / len(sample)).astype(np.uint8)
    ax.imshow(mean_img)
    ax.set_title(f"{CLASS_NAMES[idx]}\n(n={counts[idx]})", fontsize=12, fontweight="bold", color=ACCENT[idx])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(ACCENT[idx]); sp.set_linewidth(2.5)

plt.tight_layout()
fig.savefig(PLOTS / "exploration_mean_images.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: exploration_mean_images.png")

# ── 6. Pixel Intensity by Class ──────────────────────────────
header("6. Pixel Intensity Distributions")
fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
fig.suptitle("Grayscale Pixel Intensity per Class", fontsize=16, fontweight="bold", color=TXT, y=0.98)

for idx in range(NUM_CLASSES):
    ax = axes[idx//2][idx%2]; ax.set_facecolor(CARD)
    cls_paths = [image_paths[i] for i, l in enumerate(labels) if l == idx]
    sample = random.sample(cls_paths, min(80, len(cls_paths)))
    all_pixels = []
    for p in sample:
        arr = np.array(Image.open(p).convert("L")).flatten()
        all_pixels.extend(arr.tolist())
    ax.hist(all_pixels, bins=128, color=ACCENT[idx], alpha=0.85, edgecolor="none", density=True)
    ax.set_title(CLASS_NAMES[idx], fontsize=13, fontweight="bold", color=ACCENT[idx])
    ax.set_xlabel("Intensity", color=TXT, fontsize=10); ax.set_ylabel("Density", color=TXT, fontsize=10)
    ax.tick_params(colors=TXT, labelsize=9)
    ax.spines[["top","right"]].set_visible(False); ax.spines[["bottom","left"]].set_color("#444")

plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(PLOTS / "exploration_pixel_intensity.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: exploration_pixel_intensity.png")

# ── 7. Train/Val/Test Split Preview ──────────────────────────
header("7. Train/Val/Test Split")
splits = create_data_splits(image_paths, labels)
fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)
fig.suptitle(f"Stratified Data Split ({TRAIN_RATIO*100:.0f}/{VAL_RATIO*100:.0f}/{TEST_RATIO*100:.0f})",
             fontsize=16, fontweight="bold", color=TXT, y=1.02)
shorts = ["Non-Dem", "VeryMild", "Mild", "Moderate"]

for ax_i, (split, (paths, lbls)) in enumerate(splits.items()):
    ax = axes[ax_i]; ax.set_facecolor(CARD)
    cnt = Counter(lbls)
    vals = [cnt.get(i, 0) for i in range(NUM_CLASSES)]
    bars = ax.bar(shorts, vals, color=ACCENT, edgecolor="white", linewidth=0.5, zorder=3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                str(v), ha="center", fontsize=10, fontweight="bold", color=TXT)
    ax.set_title(f"{split.upper()} ({len(lbls)})", fontsize=14, fontweight="bold", color=TXT)
    ax.set_ylabel("Count", fontsize=11, color=TXT); ax.tick_params(colors=TXT)
    ax.spines[["top","right"]].set_visible(False); ax.spines[["bottom","left"]].set_color("#444")
    ax.grid(axis="y", alpha=0.15)

plt.tight_layout()
fig.savefig(PLOTS / "exploration_splits.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()

for name, (paths, lbls) in splits.items():
    print(f"  {name:6s}: {len(paths):>6} images")
print("  Saved: exploration_splits.png")

# ── Summary ──────────────────────────────────────────────────
header("DATA EXPLORATION COMPLETE")
print(f"""
  Total images  : {total}
  Classes       : {NUM_CLASSES} ({', '.join(CLASS_NAMES)})
  Image size    : Will be resized to {IMAGE_SIZE}x{IMAGE_SIZE}
  Split         : {TRAIN_RATIO:.0%} / {VAL_RATIO:.0%} / {TEST_RATIO:.0%}
  Batch size    : {BATCH_SIZE}
  Normalization : ImageNet (mean={PIXEL_MEAN}, std={PIXEL_STD})

  Plots saved to: {PLOTS}
    exploration_class_dist.png
    exploration_sample_grid.png
    exploration_image_properties.png
    exploration_mean_images.png
    exploration_pixel_intensity.png
    exploration_splits.png

  Next step: Run 03_model_training.py to train CustomCNN + ResNet-50
""")
