"""
03 - Model Training (Notebook equivalent — executable script)
==============================================================
Trains CustomCNN and ResNet-50 on the Alzheimer's MRI dataset.
Evaluates both models and compares results.

Config: BATCH_SIZE=32, NUM_EPOCHS=10 (CPU), LR=1e-4, weighted sampling ON
"""

import os, sys, time, json, logging
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEVICE, NUM_CLASSES, CLASS_NAMES, IMAGE_SIZE,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    MODELS_DIR, PLOTS_DIR, RANDOM_SEED,
)
from src.utils import set_seed, setup_logging, plot_training_curves
from src.dataset import load_dataset_from_directory, get_dataloaders
from src.models.cnn_model import CustomCNN, AlzheimerResNet50, get_cnn_model
from src.train import train_model, compute_class_weights
from src.evaluate import evaluate_model, compare_models

# Setup
set_seed(RANDOM_SEED)
logger = setup_logging()

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def header(msg):
    sep = "=" * 60
    print(f"\n{sep}\n  {msg}\n{sep}")
    logger.info(f"\n{sep}\n  {msg}\n{sep}")


# ══════════════════════════════════════════════════════════════
#  0. ENVIRONMENT CHECK
# ══════════════════════════════════════════════════════════════
header("0. Environment Check")
print(f"  Device      : {DEVICE}")
print(f"  Batch size  : {BATCH_SIZE}")
print(f"  Epochs      : {NUM_EPOCHS}")
print(f"  LR          : {LEARNING_RATE}")
print(f"  Image size  : {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"  PyTorch     : {torch.__version__}")
if torch.cuda.is_available():
    print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    print(f"  GPU Memory  : {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
else:
    print("  GPU         : None (using CPU — training will be slow)")


# ══════════════════════════════════════════════════════════════
#  1. PREPARE DATA  (CPU-fast: use subset for speed)
# ══════════════════════════════════════════════════════════════
header("1. Loading DataLoaders")

# On CPU, use a stratified subset to keep training feasible
CPU_FAST = (DEVICE.type == "cpu")
MAX_PER_CLASS = 500 if CPU_FAST else None  # None = use all data

t0 = time.time()

if MAX_PER_CLASS:
    from src.dataset import load_dataset_from_directory, create_data_splits, create_weighted_sampler
    from src.dataset import AlzheimerMRIDataset, get_train_transforms, get_val_transforms
    from torch.utils.data import DataLoader

    image_paths, labels = load_dataset_from_directory()
    # Stratified subsample
    from sklearn.model_selection import train_test_split
    sub_paths, _, sub_labels, _ = train_test_split(
        image_paths, labels,
        train_size=min(MAX_PER_CLASS * NUM_CLASSES, len(image_paths)),
        stratify=labels, random_state=RANDOM_SEED
    )
    print(f"  CPU-fast mode: using {len(sub_paths)} of {len(image_paths)} images "
          f"({MAX_PER_CLASS} per class)")

    splits = create_data_splits(sub_paths, sub_labels)
    dataloaders = {}
    for split_name, tf in [("train", get_train_transforms()),
                           ("val", get_val_transforms()),
                           ("test", get_val_transforms())]:
        paths, lbls = splits[split_name]
        ds = AlzheimerMRIDataset(paths, lbls, transform=tf)
        sampler = create_weighted_sampler(lbls) if split_name == "train" else None
        dataloaders[split_name] = DataLoader(
            ds, batch_size=BATCH_SIZE, shuffle=(sampler is None and split_name == "train"),
            sampler=sampler, num_workers=0, pin_memory=True, drop_last=(split_name == "train")
        )
else:
    dataloaders = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
        use_weighted_sampling=True,
    )

print(f"  DataLoaders ready in {time.time()-t0:.1f}s")

for split, dl in dataloaders.items():
    print(f"  {split:6s}: {len(dl.dataset):>6} samples, {len(dl)} batches")

# Compute class weights for loss function
train_labels = dataloaders["train"].dataset.labels
class_weights = compute_class_weights(train_labels)
print(f"\n  Class weights: {class_weights.tolist()}")


# ══════════════════════════════════════════════════════════════
#  2. TRAIN CUSTOM CNN
# ══════════════════════════════════════════════════════════════
header("2. Training Custom CNN")
cnn_model = CustomCNN(num_classes=NUM_CLASSES)
total_params = sum(p.numel() for p in cnn_model.parameters())
trainable = sum(p.numel() for p in cnn_model.parameters() if p.requires_grad)
print(f"  Architecture: 4-block CNN + GAP + 3-layer FC")
print(f"  Total params    : {total_params:,}")
print(f"  Trainable params: {trainable:,}")

t0 = time.time()
cnn_history = train_model(
    model=cnn_model,
    train_loader=dataloaders["train"],
    val_loader=dataloaders["val"],
    model_name="custom_cnn",
    num_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    device=DEVICE,
    class_weights=class_weights,
)
cnn_train_time = time.time() - t0
print(f"\n  Training time: {cnn_train_time/60:.1f} minutes")
print(f"  Best val accuracy: {max(cnn_history['val_acc']):.2f}%")


# ══════════════════════════════════════════════════════════════
#  3. EVALUATE CUSTOM CNN
# ══════════════════════════════════════════════════════════════
header("3. Evaluating Custom CNN on Test Set")

# Load best model checkpoint
best_cnn_path = os.path.join(MODELS_DIR, "custom_cnn_best.pth")
if os.path.exists(best_cnn_path):
    checkpoint = torch.load(best_cnn_path, map_location=DEVICE)
    cnn_model.load_state_dict(checkpoint["model_state_dict"])
    print(f"  Loaded best checkpoint from epoch {checkpoint.get('epoch', '?')}")

cnn_results = evaluate_model(
    model=cnn_model,
    dataloader=dataloaders["test"],
    model_name="Custom_CNN",
    device=DEVICE,
)

print(f"\n  Custom CNN Results:")
print(f"    Accuracy  : {cnn_results['accuracy']*100:.2f}%")
print(f"    F1 (macro): {cnn_results['f1_macro']:.4f}")
print(f"    AUC-ROC   : {cnn_results.get('auc_roc_macro', 'N/A')}")
print(f"    Kappa     : {cnn_results['cohen_kappa']:.4f}")


# ══════════════════════════════════════════════════════════════
#  4. TRAIN RESNET-50
# ══════════════════════════════════════════════════════════════
header("4. Training ResNet-50 (Transfer Learning)")
resnet_model = AlzheimerResNet50(pretrained=True, freeze_layers=True)
print(f"  Architecture: ResNet-50 (ImageNet pretrained)")
print(f"  Strategy    : Freeze conv1→layer2, fine-tune layer3→layer4→FC")
print(f"  Total params    : {resnet_model.get_total_params():,}")
print(f"  Trainable params: {resnet_model.get_trainable_params():,}")
print(f"  Frozen params   : {resnet_model.get_total_params() - resnet_model.get_trainable_params():,}")

t0 = time.time()
resnet_history = train_model(
    model=resnet_model,
    train_loader=dataloaders["train"],
    val_loader=dataloaders["val"],
    model_name="resnet50",
    num_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    device=DEVICE,
    class_weights=class_weights,
)
resnet_train_time = time.time() - t0
print(f"\n  Training time: {resnet_train_time/60:.1f} minutes")
print(f"  Best val accuracy: {max(resnet_history['val_acc']):.2f}%")


# ══════════════════════════════════════════════════════════════
#  5. EVALUATE RESNET-50
# ══════════════════════════════════════════════════════════════
header("5. Evaluating ResNet-50 on Test Set")

best_resnet_path = os.path.join(MODELS_DIR, "resnet50_best.pth")
if os.path.exists(best_resnet_path):
    checkpoint = torch.load(best_resnet_path, map_location=DEVICE)
    resnet_model.load_state_dict(checkpoint["model_state_dict"])
    print(f"  Loaded best checkpoint from epoch {checkpoint.get('epoch', '?')}")

resnet_results = evaluate_model(
    model=resnet_model,
    dataloader=dataloaders["test"],
    model_name="ResNet50",
    device=DEVICE,
)

print(f"\n  ResNet-50 Results:")
print(f"    Accuracy  : {resnet_results['accuracy']*100:.2f}%")
print(f"    F1 (macro): {resnet_results['f1_macro']:.4f}")
print(f"    AUC-ROC   : {resnet_results.get('auc_roc_macro', 'N/A')}")
print(f"    Kappa     : {resnet_results['cohen_kappa']:.4f}")


# ══════════════════════════════════════════════════════════════
#  6. MODEL COMPARISON
# ══════════════════════════════════════════════════════════════
header("6. Model Comparison")

all_results = {
    "Custom CNN": cnn_results,
    "ResNet-50": resnet_results,
}

# Comparison table
comparison_df = compare_models(all_results, save_path=str(RESULTS_DIR / "model_comparison.csv"))
print(f"\n{comparison_df.to_string(index=False)}")

# Side-by-side training curves
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Training History — Custom CNN vs ResNet-50",
             fontsize=18, fontweight="bold", y=0.98)

# CNN curves
ax = axes[0][0]
ax.plot(cnn_history["train_loss"], label="Train", linewidth=2, color="#FF6B6B")
ax.plot(cnn_history["val_loss"], label="Val", linewidth=2, color="#4ECDC4")
ax.set_title("Custom CNN — Loss", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[0][1]
ax.plot(cnn_history["train_acc"], label="Train", linewidth=2, color="#FF6B6B")
ax.plot(cnn_history["val_acc"], label="Val", linewidth=2, color="#4ECDC4")
ax.set_title("Custom CNN — Accuracy", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.grid(alpha=0.3)

# ResNet curves
ax = axes[1][0]
ax.plot(resnet_history["train_loss"], label="Train", linewidth=2, color="#FF6B6B")
ax.plot(resnet_history["val_loss"], label="Val", linewidth=2, color="#4ECDC4")
ax.set_title("ResNet-50 — Loss", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1][1]
ax.plot(resnet_history["train_acc"], label="Train", linewidth=2, color="#FF6B6B")
ax.plot(resnet_history["val_acc"], label="Val", linewidth=2, color="#4ECDC4")
ax.set_title("ResNet-50 — Accuracy", fontsize=13, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(PLOTS_DIR + "/training_comparison.png" if isinstance(PLOTS_DIR, str)
            else os.path.join(PLOTS_DIR, "training_comparison.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("\n  Saved: training_comparison.png")


# ══════════════════════════════════════════════════════════════
#  7. FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
header("TRAINING COMPLETE — FINAL SUMMARY")

print(f"""
  ┌────────────────────────────────────────────────────┐
  │ Model           Accuracy   F1-Macro   AUC-ROC     │
  │ ─────────────── ────────── ────────── ─────────── │
  │ Custom CNN      {cnn_results['accuracy']*100:6.2f}%    {cnn_results['f1_macro']:.4f}     {cnn_results.get('auc_roc_macro', 0):.4f}      │
  │ ResNet-50       {resnet_results['accuracy']*100:6.2f}%    {resnet_results['f1_macro']:.4f}     {resnet_results.get('auc_roc_macro', 0):.4f}      │
  └────────────────────────────────────────────────────┘

  Training Times:
    Custom CNN : {cnn_train_time/60:.1f} minutes
    ResNet-50  : {resnet_train_time/60:.1f} minutes

  Saved Models:
    {MODELS_DIR}/custom_cnn_best.pth
    {MODELS_DIR}/resnet50_best.pth

  Saved Plots:
    {PLOTS_DIR}/Custom_CNN_confusion_matrix.png
    {PLOTS_DIR}/Custom_CNN_roc_curves.png
    {PLOTS_DIR}/ResNet50_confusion_matrix.png
    {PLOTS_DIR}/ResNet50_roc_curves.png
    {PLOTS_DIR}/training_comparison.png
""")

# Save results JSON
results_json = {
    "custom_cnn": {
        "accuracy": cnn_results["accuracy"],
        "f1_macro": cnn_results["f1_macro"],
        "auc_roc_macro": cnn_results.get("auc_roc_macro"),
        "cohen_kappa": cnn_results["cohen_kappa"],
        "train_time_min": cnn_train_time / 60,
    },
    "resnet50": {
        "accuracy": resnet_results["accuracy"],
        "f1_macro": resnet_results["f1_macro"],
        "auc_roc_macro": resnet_results.get("auc_roc_macro"),
        "cohen_kappa": resnet_results["cohen_kappa"],
        "train_time_min": resnet_train_time / 60,
    },
}
with open(str(RESULTS_DIR / "training_results.json"), "w") as f:
    json.dump(results_json, f, indent=2, default=str)
print("  Results saved to: results/training_results.json")
