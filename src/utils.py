"""
Utility functions for Alzheimer's Disease Detection system.
Includes plotting, model management, logging, and reproducibility helpers.
"""

import os
import random
import logging
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import confusion_matrix, roc_curve, auc
from itertools import cycle

from src.config import (
    PLOTS_DIR, MODELS_DIR, LOGS_DIR,
    CLASS_NAMES, NUM_CLASSES, RANDOM_SEED, DEVICE
)


def set_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_logging(log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """Configure logging for the project."""
    log_file = log_file or os.path.join(LOGS_DIR, "training.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger(__name__)


def save_model(model: torch.nn.Module, path: str, optimizer=None, epoch: int = 0, metrics: dict = None):
    """Save PyTorch model checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
    }
    if optimizer:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_model(model: torch.nn.Module, path: str, optimizer=None, device=None):
    """Load PyTorch model checkpoint."""
    device = device or DEVICE
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("epoch", 0), checkpoint.get("metrics", {})


def plot_training_curves(history: Dict[str, List[float]], save_path: str = None):
    """Plot training and validation loss/accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    ax1.plot(history["train_loss"], label="Train Loss", linewidth=2, color="#FF6B6B")
    ax1.plot(history["val_loss"], label="Val Loss", linewidth=2, color="#4ECDC4")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(history["train_acc"], label="Train Accuracy", linewidth=2, color="#FF6B6B")
    ax2.plot(history["val_acc"], label="Val Accuracy", linewidth=2, color="#4ECDC4")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or os.path.join(PLOTS_DIR, "training_curves.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path: str = None, title: str = "Confusion Matrix"):
    """Plot confusion matrix heatmap."""
    class_names = class_names or CLASS_NAMES
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax1, cbar_kws={"shrink": 0.8})
    ax1.set_xlabel("Predicted", fontsize=12)
    ax1.set_ylabel("Actual", fontsize=12)
    ax1.set_title(f"{title} (Counts)", fontsize=14, fontweight="bold")

    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt=".2%", cmap="YlOrRd", xticklabels=class_names,
                yticklabels=class_names, ax=ax2, cbar_kws={"shrink": 0.8})
    ax2.set_xlabel("Predicted", fontsize=12)
    ax2.set_ylabel("Actual", fontsize=12)
    ax2.set_title(f"{title} (Normalized)", fontsize=14, fontweight="bold")

    plt.tight_layout()
    save_path = save_path or os.path.join(PLOTS_DIR, "confusion_matrix.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_curves(y_true, y_proba, class_names=None, save_path: str = None):
    """Plot ROC curves for multi-class classification (one-vs-rest)."""
    class_names = class_names or CLASS_NAMES
    n_classes = len(class_names)

    # Binarize labels
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = cycle(["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD"])

    # Plot ROC for each class
    all_fpr = []
    all_tpr = []
    all_auc = []
    for i, (color, name) in enumerate(zip(colors, class_names)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        all_fpr.append(fpr)
        all_tpr.append(tpr)
        all_auc.append(roc_auc)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

    # Plot diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)

    # Compute macro-average
    macro_auc = np.mean(all_auc)
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title(f"ROC Curves (Macro AUC = {macro_auc:.3f})", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or os.path.join(PLOTS_DIR, "roc_curves.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return macro_auc


def plot_model_comparison(results: Dict[str, Dict], save_path: str = None):
    """Plot bar chart comparing all models' performance."""
    model_names = list(results.keys())
    accuracies = [results[m].get("accuracy", 0) * 100 for m in model_names]
    f1_scores = [results[m].get("f1_score", 0) * 100 for m in model_names]
    auc_scores = [results[m].get("auc_roc", 0) * 100 if results[m].get("auc_roc") else 0 for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 7))
    bars1 = ax.bar(x - width, accuracies, width, label="Accuracy", color="#FF6B6B", edgecolor="white")
    bars2 = ax.bar(x, f1_scores, width, label="F1-Score", color="#4ECDC4", edgecolor="white")
    bars3 = ax.bar(x + width, auc_scores, width, label="AUC-ROC", color="#45B7D1", edgecolor="white")

    ax.set_ylabel("Score (%)", fontsize=13)
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f"{height:.1f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                          xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_path = save_path or os.path.join(PLOTS_DIR, "model_comparison.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_class_distribution(labels: List[int], class_names=None, save_path: str = None, title: str = "Class Distribution"):
    """Plot class distribution bar chart."""
    class_names = class_names or CLASS_NAMES
    counts = np.bincount(labels, minlength=len(class_names))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4"]
    bars = ax.bar(class_names, counts, color=colors[:len(class_names)], edgecolor="white", linewidth=1.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                str(count), ha="center", va="bottom", fontweight="bold", fontsize=12)

    ax.set_ylabel("Number of Samples", fontsize=13)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()

    save_path = save_path or os.path.join(PLOTS_DIR, "class_distribution.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def get_device_info() -> str:
    """Get information about the compute device."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        return f"GPU: {gpu_name} ({gpu_mem:.1f} GB)"
    return "CPU"
