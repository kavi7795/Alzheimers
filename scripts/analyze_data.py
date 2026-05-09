"""
Comprehensive Data Analysis for Alzheimer's MRI Dataset.
Generates statistics, visualizations, and a full analysis report.
"""

import os
import sys
import random
import numpy as np
from pathlib import Path
from collections import Counter
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ── Project paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
CLASS_LABELS = ["Non\nDemented", "Very Mild\nDemented", "Mild\nDemented", "Moderate\nDemented"]

# Colour palette
COLORS = ["#2ecc71", "#f39c12", "#e74c3c", "#8e44ad"]
BG_COLOR = "#1a1a2e"
CARD_COLOR = "#16213e"
TEXT_COLOR = "#e0e0e0"

random.seed(42)
np.random.seed(42)


# ── Helpers ────────────────────────────────────────────────────
def get_image_paths(class_name):
    """Return sorted list of image file paths for a class."""
    d = RAW_DIR / class_name
    if not d.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted([f for f in d.iterdir() if f.suffix.lower() in exts])


def load_image(path, size=(224, 224)):
    """Load and resize an image as a numpy array."""
    img = Image.open(path).convert("RGB").resize(size)
    return np.array(img)


def compute_image_stats(paths, sample_n=200):
    """Compute per-channel mean/std and resolution info from a sample."""
    sample = random.sample(paths, min(sample_n, len(paths)))
    widths, heights, sizes_kb = [], [], []
    pixel_means, pixel_stds = [], []

    for p in sample:
        img = Image.open(p).convert("RGB")
        w, h = img.size
        widths.append(w)
        heights.append(h)
        sizes_kb.append(p.stat().st_size / 1024)

        arr = np.array(img, dtype=np.float32) / 255.0
        pixel_means.append(arr.mean(axis=(0, 1)))
        pixel_stds.append(arr.std(axis=(0, 1)))

    return {
        "widths": widths,
        "heights": heights,
        "sizes_kb": sizes_kb,
        "mean_rgb": np.mean(pixel_means, axis=0),
        "std_rgb": np.mean(pixel_stds, axis=0),
    }


# ══════════════════════════════════════════════════════════════
#  ANALYSIS
# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("  Alzheimer's MRI Dataset — Comprehensive Analysis")
print("=" * 60)

# 1. Count images per class
class_counts = {}
all_paths = {}
for cls in CLASS_NAMES:
    paths = get_image_paths(cls)
    class_counts[cls] = len(paths)
    all_paths[cls] = paths
    print(f"  {cls:25s}: {len(paths):>5} images")

total = sum(class_counts.values())
print(f"  {'TOTAL':25s}: {total:>5} images")

# 2. Per-class image statistics
print("\n── Per-Class Pixel Statistics (sampled) ──")
class_stats = {}
for cls in CLASS_NAMES:
    if class_counts[cls] == 0:
        continue
    stats = compute_image_stats(all_paths[cls])
    class_stats[cls] = stats
    m = stats["mean_rgb"]
    s = stats["std_rgb"]
    print(f"  {cls:25s} | Mean RGB: ({m[0]:.3f}, {m[1]:.3f}, {m[2]:.3f}) "
          f"| Std RGB: ({s[0]:.3f}, {s[1]:.3f}, {s[2]:.3f})")


# ══════════════════════════════════════════════════════════════
#  PLOT 1: Class Distribution (Bar + Pie)
# ══════════════════════════════════════════════════════════════
print("\n── Generating plots... ──")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG_COLOR)

# Bar chart
ax = axes[0]
ax.set_facecolor(CARD_COLOR)
counts = [class_counts[c] for c in CLASS_NAMES]
bars = ax.bar(CLASS_LABELS, counts, color=COLORS, edgecolor="white", linewidth=0.5,
              width=0.6, zorder=3)
for bar, cnt in zip(bars, counts):
    pct = cnt / total * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 40,
            f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom",
            fontsize=11, fontweight="bold", color=TEXT_COLOR)
ax.set_ylabel("Number of Images", fontsize=13, color=TEXT_COLOR)
ax.set_title("Class Distribution", fontsize=15, fontweight="bold",
             color=TEXT_COLOR, pad=15)
ax.tick_params(colors=TEXT_COLOR, labelsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["bottom", "left"]].set_color("#444")
ax.grid(axis="y", alpha=0.2, color="#888")

# Pie chart
ax2 = axes[1]
ax2.set_facecolor(BG_COLOR)
wedges, texts, autotexts = ax2.pie(
    counts, labels=CLASS_LABELS, colors=COLORS, autopct="%1.1f%%",
    startangle=140, pctdistance=0.8, textprops={"color": TEXT_COLOR, "fontsize": 11},
    wedgeprops={"edgecolor": BG_COLOR, "linewidth": 2}
)
for at in autotexts:
    at.set_fontweight("bold")
ax2.set_title("Class Proportions", fontsize=15, fontweight="bold",
              color=TEXT_COLOR, pad=15)

plt.tight_layout(pad=2)
fig.savefig(PLOTS_DIR / "01_class_distribution.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 01_class_distribution.png")


# ══════════════════════════════════════════════════════════════
#  PLOT 2: Sample Images Grid
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(4, 6, figsize=(18, 13), facecolor=BG_COLOR)
fig.suptitle("Sample MRI Images per Class", fontsize=18, fontweight="bold",
             color=TEXT_COLOR, y=0.98)

for row, cls in enumerate(CLASS_NAMES):
    paths = all_paths[cls]
    samples = random.sample(paths, min(6, len(paths)))
    for col in range(6):
        ax = axes[row][col]
        ax.set_facecolor(CARD_COLOR)
        if col < len(samples):
            img = load_image(samples[col])
            ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(COLORS[row])
            spine.set_linewidth(2)
        if col == 0:
            ax.set_ylabel(cls, fontsize=11, fontweight="bold",
                          color=COLORS[row], rotation=90, labelpad=10)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS_DIR / "02_sample_images.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 02_sample_images.png")


# ══════════════════════════════════════════════════════════════
#  PLOT 3: Pixel Intensity Distribution per Class
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG_COLOR)
fig.suptitle("Pixel Intensity Distributions (Grayscale)", fontsize=16,
             fontweight="bold", color=TEXT_COLOR, y=0.98)

for idx, cls in enumerate(CLASS_NAMES):
    ax = axes[idx // 2][idx % 2]
    ax.set_facecolor(CARD_COLOR)
    sample = random.sample(all_paths[cls], min(100, len(all_paths[cls])))
    all_pixels = []
    for p in sample:
        img = Image.open(p).convert("L")  # grayscale
        all_pixels.extend(np.array(img).flatten().tolist())

    ax.hist(all_pixels, bins=128, color=COLORS[idx], alpha=0.85,
            edgecolor="none", density=True)
    ax.set_title(cls, fontsize=13, fontweight="bold", color=COLORS[idx])
    ax.set_xlabel("Pixel Intensity", fontsize=10, color=TEXT_COLOR)
    ax.set_ylabel("Density", fontsize=10, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#444")

plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(PLOTS_DIR / "03_pixel_intensity.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 03_pixel_intensity.png")


# ══════════════════════════════════════════════════════════════
#  PLOT 4: Mean Image per Class
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 4, figsize=(18, 5), facecolor=BG_COLOR)
fig.suptitle("Average MRI Image per Class", fontsize=16, fontweight="bold",
             color=TEXT_COLOR, y=1.02)

for idx, cls in enumerate(CLASS_NAMES):
    ax = axes[idx]
    ax.set_facecolor(CARD_COLOR)
    sample = random.sample(all_paths[cls], min(200, len(all_paths[cls])))
    mean_img = np.zeros((224, 224, 3), dtype=np.float64)
    for p in sample:
        mean_img += load_image(p).astype(np.float64)
    mean_img /= len(sample)
    mean_img = mean_img.astype(np.uint8)

    ax.imshow(mean_img)
    ax.set_title(f"{cls}\n(n={class_counts[cls]})", fontsize=12,
                 fontweight="bold", color=COLORS[idx])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(COLORS[idx])
        spine.set_linewidth(2)

plt.tight_layout()
fig.savefig(PLOTS_DIR / "04_mean_images.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 04_mean_images.png")


# ══════════════════════════════════════════════════════════════
#  PLOT 5: Imbalance Ratio + Recommended Strategy
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

max_count = max(counts)
ratios = [max_count / c for c in counts]
bars = ax.barh(CLASS_LABELS, ratios, color=COLORS, edgecolor="white",
               linewidth=0.5, height=0.5, zorder=3)
for bar, r, c in zip(bars, ratios, counts):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            f"{r:.1f}x  ({c} imgs)", va="center", fontsize=12,
            fontweight="bold", color=TEXT_COLOR)

ax.set_xlabel("Imbalance Ratio (relative to largest class)", fontsize=13,
              color=TEXT_COLOR)
ax.set_title("Class Imbalance Analysis", fontsize=15, fontweight="bold",
             color=TEXT_COLOR, pad=15)
ax.tick_params(colors=TEXT_COLOR, labelsize=12)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["bottom", "left"]].set_color("#444")
ax.grid(axis="x", alpha=0.2, color="#888")
ax.invert_yaxis()

# Add warning annotation
ax.text(0.98, 0.02,
        "⚠ ModerateDemented is 50x under-represented\n"
        "   → Augmentation + Class Weighting recommended",
        transform=ax.transAxes, fontsize=11, color="#e74c3c",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#2c1010", edgecolor="#e74c3c",
                  alpha=0.9))

plt.tight_layout()
fig.savefig(PLOTS_DIR / "05_imbalance_analysis.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 05_imbalance_analysis.png")


# ══════════════════════════════════════════════════════════════
#  PLOT 6: File Size Distribution
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

for idx, cls in enumerate(CLASS_NAMES):
    sizes = class_stats[cls]["sizes_kb"]
    ax.hist(sizes, bins=30, alpha=0.6, color=COLORS[idx], label=cls,
            edgecolor="none")

ax.set_xlabel("File Size (KB)", fontsize=13, color=TEXT_COLOR)
ax.set_ylabel("Count", fontsize=13, color=TEXT_COLOR)
ax.set_title("Image File Size Distribution", fontsize=15, fontweight="bold",
             color=TEXT_COLOR, pad=15)
ax.legend(fontsize=11, facecolor=CARD_COLOR, edgecolor="#444", labelcolor=TEXT_COLOR)
ax.tick_params(colors=TEXT_COLOR, labelsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["bottom", "left"]].set_color("#444")

plt.tight_layout()
fig.savefig(PLOTS_DIR / "06_file_size_dist.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 06_file_size_dist.png")


# ══════════════════════════════════════════════════════════════
#  PLOT 7: Per-Channel Mean Comparison
# ══════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

x = np.arange(len(CLASS_NAMES))
width = 0.22
channel_colors = ["#e74c3c", "#2ecc71", "#3498db"]
channel_names = ["Red", "Green", "Blue"]

for ch in range(3):
    means = [class_stats[cls]["mean_rgb"][ch] for cls in CLASS_NAMES]
    stds = [class_stats[cls]["std_rgb"][ch] for cls in CLASS_NAMES]
    ax.bar(x + ch * width, means, width, color=channel_colors[ch],
           label=f"{channel_names[ch]} Channel", edgecolor="white",
           linewidth=0.5, zorder=3)

ax.set_xticks(x + width)
ax.set_xticklabels(CLASS_LABELS)
ax.set_ylabel("Mean Pixel Value (0-1)", fontsize=13, color=TEXT_COLOR)
ax.set_title("Per-Channel Mean Pixel Intensity by Class", fontsize=15,
             fontweight="bold", color=TEXT_COLOR, pad=15)
ax.legend(fontsize=11, facecolor=CARD_COLOR, edgecolor="#444", labelcolor=TEXT_COLOR)
ax.tick_params(colors=TEXT_COLOR, labelsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["bottom", "left"]].set_color("#444")
ax.grid(axis="y", alpha=0.2, color="#888")

plt.tight_layout()
fig.savefig(PLOTS_DIR / "07_channel_means.png", dpi=150, bbox_inches="tight",
            facecolor=BG_COLOR)
plt.close()
print("  ✓ 07_channel_means.png")


# ══════════════════════════════════════════════════════════════
#  SUMMARY REPORT
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  ANALYSIS SUMMARY")
print("=" * 60)
print(f"\n  Dataset Location : {RAW_DIR}")
print(f"  Total Images     : {total}")
print(f"  Number of Classes: {len(CLASS_NAMES)}")
print(f"\n  Class Distribution:")
for cls, cnt in class_counts.items():
    pct = cnt / total * 100
    print(f"    {cls:25s}: {cnt:>5} ({pct:5.1f}%)")

print(f"\n  Imbalance Ratio (max/min): {max(counts)/min(counts):.1f}x")

print(f"\n  Key Observations:")
print(f"    1. SEVERE class imbalance — ModerateDemented has only {min(counts)} samples")
print(f"    2. NonDemented dominates with {max(counts)} samples (50%)")
print(f"    3. Recommended mitigations:")
print(f"       • Data augmentation (especially for ModerateDemented)")
print(f"       • Class-weighted loss function")
print(f"       • Oversampling minority classes (SMOTE or random oversampling)")
print(f"       • Stratified train/val/test splitting")

print(f"\n  Plots saved to: {PLOTS_DIR}")
print("=" * 60)
