"""
Evaluation Framework for Alzheimer's Disease Detection Models.
Comprehensive metrics including Accuracy, F1, Sensitivity, Specificity, AUC-ROC.
"""

import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, auc, cohen_kappa_score, matthews_corrcoef
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

from src.config import (
    DEVICE, CLASS_NAMES, NUM_CLASSES, RESULTS_DIR, PLOTS_DIR
)
from src.utils import plot_confusion_matrix, plot_roc_curves

logger = logging.getLogger(__name__)


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device = DEVICE,
    is_fusion: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get model predictions on a dataset.
    
    Returns:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        if is_fusion:
            images, clinical, labels = batch
            images, clinical = images.to(device), clinical.to(device)
            outputs = model(images, clinical)
        else:
            images, labels = batch
            images = images.to(device)
            outputs = model(images)

        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        all_labels.append(labels.numpy())
        all_preds.append(predicted.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def compute_sensitivity_specificity(y_true, y_pred, num_classes=NUM_CLASSES):
    """Compute per-class sensitivity (recall) and specificity."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    results = {}

    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        results[CLASS_NAMES[i]] = {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        }

    return results


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    model_name: str = "model",
    device: torch.device = DEVICE,
    is_fusion: bool = False,
    save_plots: bool = True,
) -> Dict[str, Any]:
    """
    Comprehensive model evaluation.
    
    Returns:
        Dictionary with all evaluation metrics and visualizations
    """
    model = model.to(device)
    y_true, y_pred, y_proba = get_predictions(model, dataloader, device, is_fusion)

    # Core metrics
    accuracy = accuracy_score(y_true, y_pred)
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    f1_macro = f1_score(y_true, y_pred, average="macro")
    precision = precision_score(y_true, y_pred, average="weighted")
    recall = recall_score(y_true, y_pred, average="weighted")

    # Per-class sensitivity and specificity
    sens_spec = compute_sensitivity_specificity(y_true, y_pred)

    # AUC-ROC
    try:
        y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
        auc_roc_macro = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
        auc_roc_weighted = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="weighted")

        # Per-class AUC
        per_class_auc = {}
        for i, name in enumerate(CLASS_NAMES):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            per_class_auc[name] = auc(fpr, tpr)
    except Exception as e:
        logger.warning(f"AUC-ROC computation error: {e}")
        auc_roc_macro = auc_roc_weighted = None
        per_class_auc = {}

    # Additional metrics
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    # Classification report
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)

    results = {
        "model_name": model_name,
        "accuracy": accuracy,
        "f1_weighted": f1_weighted,
        "f1_macro": f1_macro,
        "precision": precision,
        "recall": recall,
        "auc_roc_macro": auc_roc_macro,
        "auc_roc_weighted": auc_roc_weighted,
        "per_class_auc": per_class_auc,
        "sensitivity_specificity": sens_spec,
        "cohen_kappa": kappa,
        "matthews_corrcoef": mcc,
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Evaluation Results: {model_name}")
    logger.info(f"{'='*60}")
    logger.info(f"Accuracy:      {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info(f"F1 (weighted): {f1_weighted:.4f}")
    logger.info(f"F1 (macro):    {f1_macro:.4f}")
    logger.info(f"Precision:     {precision:.4f}")
    logger.info(f"Recall:        {recall:.4f}")
    if auc_roc_macro:
        logger.info(f"AUC-ROC:       {auc_roc_macro:.4f}")
    logger.info(f"Cohen's Kappa: {kappa:.4f}")
    logger.info(f"MCC:           {mcc:.4f}")

    logger.info(f"\nPer-Class Sensitivity & Specificity:")
    for name, metrics in sens_spec.items():
        logger.info(f"  {name}: Sens={metrics['sensitivity']:.4f}, Spec={metrics['specificity']:.4f}")

    # Save plots
    if save_plots:
        plot_confusion_matrix(
            y_true, y_pred,
            save_path=os.path.join(PLOTS_DIR, f"{model_name}_confusion_matrix.png"),
            title=f"{model_name} Confusion Matrix"
        )
        if y_proba is not None:
            plot_roc_curves(
                y_true, y_proba,
                save_path=os.path.join(PLOTS_DIR, f"{model_name}_roc_curves.png")
            )

    return results


def compare_models(all_results: Dict[str, Dict], save_path: str = None) -> pd.DataFrame:
    """Create comparison table of all models."""
    rows = []
    for name, res in all_results.items():
        rows.append({
            "Model": name,
            "Accuracy (%)": f"{res['accuracy']*100:.2f}",
            "F1-Score": f"{res.get('f1_weighted', res.get('f1_score', 0)):.4f}",
            "AUC-ROC": f"{res.get('auc_roc_macro', res.get('auc_roc', 0)):.4f}" if res.get('auc_roc_macro') or res.get('auc_roc') else "N/A",
            "Cohen's κ": f"{res.get('cohen_kappa', 0):.4f}" if res.get('cohen_kappa') else "N/A",
        })

    df = pd.DataFrame(rows)
    save_path = save_path or os.path.join(RESULTS_DIR, "model_comparison.csv")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(f"\nModel Comparison:\n{df.to_string(index=False)}")
    return df
