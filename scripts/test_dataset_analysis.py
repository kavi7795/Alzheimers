"""
Dataset Analysis & Testing Script
==================================
Tests every component of src/dataset.py with the REAL MRI data,
then generates detailed analysis plots and a summary report.

Sections:
  1. Load raw images from data/raw/
  2. Validate class directories & image integrity
  3. Stratified train/val/test splitting
  4. Weighted sampler verification
  5. DataLoader pipeline test (transforms, batching)
  6. Augmentation visual comparison
  7. Summary statistics & plots
"""

import os, sys, time, random
import numpy as np
import torch
from pathlib import Path
from collections import Counter
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision.utils import make_grid
import warnings
warnings.filterwarnings("ignore")

# ── Ensure project root is on path ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES,
    IMAGE_SIZE, PIXEL_MEAN, PIXEL_STD,
    RAW_DATA_DIR, BATCH_SIZE, RANDOM_SEED,
)
from src.dataset import (
    load_dataset_from_directory,
    create_data_splits,
    create_weighted_sampler,
    get_dataloaders,
    get_train_transforms,
    get_val_transforms,
    AlzheimerMRIDataset,
)

PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──
BG      = "#0f0f1a"
CARD    = "#1a1a2e"
TEXT    = "#e0e0e0"
ACCENT  = ["#2ecc71", "#f39c12", "#e74c3c", "#8e44ad"]
SHORT   = ["Non-Dem", "VeryMild", "Mild", "Moderate"]

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

passed = 0
failed = 0


def header(msg):
    print(f"\n{'='*60}\n  {msg}\n{'='*60}")


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  [PASS] {name}  {detail}")
    else:
        failed += 1
        print(f"  [FAIL] {name}  {detail}")


# ══════════════════════════════════════════════════════════════
#  1. LOAD RAW DATA
# ══════════════════════════════════════════════════════════════
header("1/7  Loading raw dataset")
t0 = time.time()
image_paths, labels = load_dataset_from_directory()
load_time = time.time() - t0

total = len(image_paths)
print(f"  Loaded {total} images in {load_time:.2f}s from {RAW_DATA_DIR}")

counts = Counter(labels)
for idx, cls in enumerate(CLASS_NAMES):
    c = counts.get(idx, 0)
    pct = c / total * 100 if total else 0
    print(f"    {cls:25s}: {c:>5}  ({pct:5.1f}%)")

check("Total image count", total == 6400, f"(got {total})")
check("All 4 classes present", len(counts) == NUM_CLASSES)
check("Labels range valid", set(labels) == {0, 1, 2, 3})


# ══════════════════════════════════════════════════════════════
#  2. IMAGE INTEGRITY CHECK
# ══════════════════════════════════════════════════════════════
header("2/7  Validating image integrity (sample of 200)")
sample_idxs = random.sample(range(total), min(200, total))
corrupt = []
sizes = set()

for i in sample_idxs:
    try:
        img = Image.open(image_paths[i])
        img.verify()
        img = Image.open(image_paths[i]).convert("RGB")
        sizes.add(img.size)
    except Exception as e:
        corrupt.append((image_paths[i], str(e)))

check("No corrupt images", len(corrupt) == 0,
      f"({len(corrupt)} corrupt)" if corrupt else "")
print(f"  Unique resolutions found: {sizes}")
check("Consistent resolution", len(sizes) <= 3,
      f"({len(sizes)} unique sizes)")


# ══════════════════════════════════════════════════════════════
#  3. STRATIFIED SPLITTING
# ══════════════════════════════════════════════════════════════
header("3/7  Stratified train/val/test split")
splits = create_data_splits(image_paths, labels)

split_info = {}
for name, (paths, lbls) in splits.items():
    cnt = Counter(lbls)
    split_info[name] = {"total": len(paths), "counts": cnt}
    print(f"  {name:6s}: {len(paths):>5} total  |  " +
          "  ".join(f"{CLASS_NAMES[i]}={cnt.get(i,0)}" for i in range(NUM_CLASSES)))

# Verify no data leakage
train_set = set(splits["train"][0])
val_set = set(splits["val"][0])
test_set = set(splits["test"][0])
check("No train/val overlap", len(train_set & val_set) == 0)
check("No train/test overlap", len(train_set & test_set) == 0)
check("No val/test overlap", len(val_set & test_set) == 0)
check("All samples accounted for",
      len(train_set) + len(val_set) + len(test_set) == total)

# Verify stratification — proportions should be roughly the same
for cls_idx in range(NUM_CLASSES):
    orig_pct = counts[cls_idx] / total
    for name in ["train", "val", "test"]:
        split_pct = split_info[name]["counts"].get(cls_idx, 0) / split_info[name]["total"]
        drift = abs(orig_pct - split_pct)
        check(f"Stratification {name}/{CLASS_NAMES[cls_idx]}",
              drift < 0.05, f"(drift={drift:.3f})")


# ══════════════════════════════════════════════════════════════
#  4. WEIGHTED SAMPLER
# ══════════════════════════════════════════════════════════════
header("4/7  Weighted random sampler")
train_labels = splits["train"][1]
sampler = create_weighted_sampler(train_labels)

check("Sampler length matches train size",
      sampler.num_samples == len(train_labels))

# Simulate sampling to verify class balance
sampled_labels = [train_labels[i] for i in list(sampler)]
sampled_counts = Counter(sampled_labels)
print(f"  Sampled distribution (1 epoch):")
for i in range(NUM_CLASSES):
    pct = sampled_counts.get(i, 0) / len(sampled_labels) * 100
    print(f"    {CLASS_NAMES[i]:25s}: {sampled_counts.get(i,0):>5}  ({pct:5.1f}%)")

# Weighted sampler should make minority classes appear more often
min_class_pct = sampled_counts.get(3, 0) / len(sampled_labels)
check("Minority class oversampled (>5%)", min_class_pct > 0.05,
      f"(ModerateDemented={min_class_pct*100:.1f}%)")


# ══════════════════════════════════════════════════════════════
#  5. DATALOADER PIPELINE
# ══════════════════════════════════════════════════════════════
header("5/7  DataLoader pipeline test")
t0 = time.time()
dataloaders = get_dataloaders(batch_size=16, num_workers=0, use_weighted_sampling=True)
dl_time = time.time() - t0
print(f"  DataLoaders created in {dl_time:.2f}s")

for split_name, dl in dataloaders.items():
    batch = next(iter(dl))
    imgs, lbls = batch
    print(f"  {split_name:6s} batch: images={imgs.shape}, labels={lbls.shape}, "
          f"dtype={imgs.dtype}, range=[{imgs.min():.2f}, {imgs.max():.2f}]")

    check(f"{split_name} batch shape",
          imgs.shape == torch.Size([16, 3, IMAGE_SIZE, IMAGE_SIZE]) or
          imgs.shape[1:] == torch.Size([3, IMAGE_SIZE, IMAGE_SIZE]))
    check(f"{split_name} normalized (not 0-255)",
          imgs.min() < 0 or imgs.max() < 2.0)


# ══════════════════════════════════════════════════════════════
#  6. AUGMENTATION VISUAL COMPARISON
# ══════════════════════════════════════════════════════════════
header("6/7  Generating augmentation comparison plot")

train_tf = get_train_transforms()
val_tf = get_val_transforms()

# Pick one image per class
fig, axes = plt.subplots(4, 7, figsize=(21, 13), facecolor=BG)
fig.suptitle("Augmentation Pipeline: Original vs 6 Augmented Variants",
             fontsize=18, fontweight="bold", color=TEXT, y=0.98)

for row, cls in enumerate(CLASS_NAMES):
    cls_dir = os.path.join(RAW_DATA_DIR, cls)
    img_name = sorted(os.listdir(cls_dir))[0]
    img_path = os.path.join(cls_dir, img_name)
    pil_img = Image.open(img_path).convert("RGB")

    # Column 0: original (val transform)
    ax = axes[row][0]
    ax.set_facecolor(CARD)
    orig_tensor = val_tf(pil_img)
    # Denormalize for display
    orig_disp = orig_tensor.clone()
    for c in range(3):
        orig_disp[c] = orig_disp[c] * PIXEL_STD[c] + PIXEL_MEAN[c]
    orig_disp = orig_disp.clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(orig_disp)
    ax.set_title("Original" if row == 0 else "", fontsize=10, color=TEXT)
    ax.set_ylabel(cls, fontsize=10, fontweight="bold", color=ACCENT[row],
                  rotation=90, labelpad=8)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(ACCENT[row]); sp.set_linewidth(2)

    # Columns 1-6: augmented
    for col in range(1, 7):
        ax = axes[row][col]
        ax.set_facecolor(CARD)
        aug_tensor = train_tf(pil_img)
        aug_disp = aug_tensor.clone()
        for c in range(3):
            aug_disp[c] = aug_disp[c] * PIXEL_STD[c] + PIXEL_MEAN[c]
        aug_disp = aug_disp.clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(aug_disp)
        ax.set_title(f"Aug #{col}" if row == 0 else "", fontsize=10, color=TEXT)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(ACCENT[row]); sp.set_linewidth(1.5)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS_DIR / "08_augmentation_comparison.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: 08_augmentation_comparison.png")


# ══════════════════════════════════════════════════════════════
#  7. SPLIT DISTRIBUTION PLOTS
# ══════════════════════════════════════════════════════════════
header("7/7  Generating split distribution plots")

fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=BG)
fig.suptitle("Class Distribution Across Train / Val / Test Splits",
             fontsize=16, fontweight="bold", color=TEXT, y=1.02)

for ax_idx, (split_name, (paths, lbls)) in enumerate(splits.items()):
    ax = axes[ax_idx]
    ax.set_facecolor(CARD)
    cnt = Counter(lbls)
    values = [cnt.get(i, 0) for i in range(NUM_CLASSES)]
    bars = ax.bar(SHORT, values, color=ACCENT, edgecolor="white", linewidth=0.5,
                  width=0.6, zorder=3)
    for bar, v in zip(bars, values):
        pct = v / len(lbls) * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{v}\n({pct:.1f}%)", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=TEXT)
    ax.set_title(f"{split_name.upper()} ({len(lbls)} images)",
                 fontsize=14, fontweight="bold", color=TEXT, pad=10)
    ax.set_ylabel("Count", fontsize=11, color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#444")
    ax.grid(axis="y", alpha=0.15, color="#888")

plt.tight_layout()
fig.savefig(PLOTS_DIR / "09_split_distribution.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: 09_split_distribution.png")

# ── Sampler balance comparison ──
fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG)
fig.suptitle("Effect of Weighted Sampling on Class Balance",
             fontsize=16, fontweight="bold", color=TEXT, y=1.02)

# Before (raw train distribution)
ax = axes[0]
ax.set_facecolor(CARD)
raw_cnt = Counter(splits["train"][1])
raw_vals = [raw_cnt.get(i, 0) for i in range(NUM_CLASSES)]
ax.bar(SHORT, raw_vals, color=ACCENT, edgecolor="white", linewidth=0.5, zorder=3)
for i, v in enumerate(raw_vals):
    ax.text(i, v + 5, str(v), ha="center", fontsize=10, fontweight="bold", color=TEXT)
ax.set_title("Without Weighted Sampling", fontsize=13, fontweight="bold", color=TEXT)
ax.set_ylabel("Samples per Epoch", fontsize=11, color=TEXT)
ax.tick_params(colors=TEXT)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["bottom", "left"]].set_color("#444")

# After (weighted sampler distribution)
ax = axes[1]
ax.set_facecolor(CARD)
ws_vals = [sampled_counts.get(i, 0) for i in range(NUM_CLASSES)]
ax.bar(SHORT, ws_vals, color=ACCENT, edgecolor="white", linewidth=0.5, zorder=3)
for i, v in enumerate(ws_vals):
    ax.text(i, v + 5, str(v), ha="center", fontsize=10, fontweight="bold", color=TEXT)
ax.set_title("With Weighted Sampling", fontsize=13, fontweight="bold", color=TEXT)
ax.set_ylabel("Samples per Epoch", fontsize=11, color=TEXT)
ax.tick_params(colors=TEXT)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["bottom", "left"]].set_color("#444")

plt.tight_layout()
fig.savefig(PLOTS_DIR / "10_weighted_sampling.png", dpi=150,
            bbox_inches="tight", facecolor=BG)
plt.close()
print("  Saved: 10_weighted_sampling.png")


# ══════════════════════════════════════════════════════════════
#  FINAL REPORT
# ══════════════════════════════════════════════════════════════
header("DATASET ANALYSIS — FINAL REPORT")
print(f"""
  Total images     : {total}
  Classes          : {NUM_CLASSES}
  Image size       : {IMAGE_SIZE}x{IMAGE_SIZE}
  Normalization    : ImageNet (mean={PIXEL_MEAN}, std={PIXEL_STD})
  Train/Val/Test   : {split_info['train']['total']}/{split_info['val']['total']}/{split_info['test']['total']}
  Weighted sampler : Enabled (balances minority classes)
  Augmentations    : Flip, Rotation(15), Jitter, Zoom

  Tests passed     : {passed}
  Tests failed     : {failed}
""")

if failed == 0:
    print("  " + "="*50)
    print("  ALL TESTS PASSED — Dataset pipeline is ready!")
    print("  " + "="*50)
else:
    print(f"  WARNING: {failed} test(s) failed. Review output above.")

print(f"\n  Plots saved to: {PLOTS_DIR}")
print(f"    08_augmentation_comparison.png")
print(f"    09_split_distribution.png")
print(f"    10_weighted_sampling.png")
