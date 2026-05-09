"""
Main Script - Alzheimer's Disease Detection System
Runs the complete ML pipeline: preprocessing, training, evaluation, and explainability.
Uses synthetic demo data when real MRI dataset is not available.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from src.config import (
    DEVICE, NUM_CLASSES, CLASS_NAMES, IMAGE_SIZE,
    RAW_DATA_DIR, MODELS_DIR, PLOTS_DIR, RESULTS_DIR
)
from src.utils import set_seed, get_device_info, plot_training_curves, plot_confusion_matrix, plot_roc_curves, plot_model_comparison
from src.models.cnn_model import CustomCNN, AlzheimerResNet50
from src.models.lstm_model import ClinicalLSTM
from src.models.ml_models import SVMClassifier, RandomForestModel, XGBoostModel
from src.train import EarlyStopping, compute_class_weights
from src.evaluate import compute_sensitivity_specificity
from src.explainability import GradCAM

# Set seed
set_seed(42)

def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def create_synthetic_data(num_samples=400, img_size=IMAGE_SIZE):
    """Create synthetic data for demonstration."""
    print("  Creating synthetic MRI data for demonstration...")
    images = torch.randn(num_samples, 3, img_size, img_size)
    labels = torch.randint(0, NUM_CLASSES, (num_samples,))
    
    # Make data slightly separable
    for i in range(NUM_CLASSES):
        mask = labels == i
        images[mask] += (i * 0.3)
    
    return images, labels

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, 100.0 * correct / total

@torch.no_grad()
def evaluate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * labels.size(0)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    return total_loss / total, 100.0 * correct / total, np.array(all_labels), np.array(all_preds), np.array(all_probs)

# ================================================================
# MAIN EXECUTION
# ================================================================
if __name__ == "__main__":
    
    print_header("Alzheimer's Disease Detection Using ML and AI")
    print(f"  Device: {get_device_info()}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  Classes: {CLASS_NAMES}")
    
    # ---- Step 1: Data Preparation ----
    print_header("Step 1: Data Preparation")
    
    # Check for real dataset
    has_real_data = os.path.exists(RAW_DATA_DIR) and any(
        os.path.isdir(os.path.join(RAW_DATA_DIR, c)) and len(os.listdir(os.path.join(RAW_DATA_DIR, c))) > 0
        for c in CLASS_NAMES if os.path.exists(os.path.join(RAW_DATA_DIR, c))
    )
    
    if has_real_data:
        print("  Real MRI dataset found! Loading...")
        from src.dataset import get_dataloaders
        dataloaders = get_dataloaders(batch_size=32)
        train_loader = dataloaders["train"]
        val_loader = dataloaders["val"]
        test_loader = dataloaders["test"]
    else:
        print("  No MRI dataset found. Using synthetic demo data.")
        images, labels = create_synthetic_data(num_samples=400)
        
        # Split: 280 train, 60 val, 60 test
        train_dataset = TensorDataset(images[:280], labels[:280])
        val_dataset = TensorDataset(images[280:340], labels[280:340])
        test_dataset = TensorDataset(images[340:], labels[340:])
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32)
        test_loader = DataLoader(test_dataset, batch_size=32)
    
    print(f"  Train: {len(train_loader.dataset)} samples ({len(train_loader)} batches)")
    print(f"  Val:   {len(val_loader.dataset)} samples")
    print(f"  Test:  {len(test_loader.dataset)} samples")
    
    # ---- Step 2: Train Custom CNN ----
    print_header("Step 2: Training Custom CNN (5 epochs demo)")
    
    cnn = CustomCNN(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(cnn.parameters(), lr=1e-3)
    
    cnn_history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    for epoch in range(5):
        train_loss, train_acc = train_epoch(cnn, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc, _, _, _ = evaluate_epoch(cnn, val_loader, criterion, DEVICE)
        cnn_history["train_loss"].append(train_loss)
        cnn_history["val_loss"].append(val_loss)
        cnn_history["train_acc"].append(train_acc)
        cnn_history["val_acc"].append(val_acc)
        print(f"  Epoch {epoch+1}/5 | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}%")
    
    # Evaluate CNN on test set
    _, cnn_test_acc, cnn_y_true, cnn_y_pred, cnn_y_proba = evaluate_epoch(cnn, test_loader, criterion, DEVICE)
    print(f"  >> CNN Test Accuracy: {cnn_test_acc:.2f}%")
    
    # Save training curves
    plot_training_curves(cnn_history, save_path=os.path.join(PLOTS_DIR, "cnn_training_curves.png"))
    print(f"  >> Training curves saved to {PLOTS_DIR}")
    
    # ---- Step 3: Train ResNet-50 ----
    print_header("Step 3: Training ResNet-50 (5 epochs demo)")
    
    resnet = AlzheimerResNet50(pretrained=True, freeze_layers=True).to(DEVICE)
    optimizer_resnet = torch.optim.Adam(filter(lambda p: p.requires_grad, resnet.parameters()), lr=1e-4)
    
    resnet_history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    for epoch in range(5):
        train_loss, train_acc = train_epoch(resnet, train_loader, criterion, optimizer_resnet, DEVICE)
        val_loss, val_acc, _, _, _ = evaluate_epoch(resnet, val_loader, criterion, DEVICE)
        resnet_history["train_loss"].append(train_loss)
        resnet_history["val_loss"].append(val_loss)
        resnet_history["train_acc"].append(train_acc)
        resnet_history["val_acc"].append(val_acc)
        print(f"  Epoch {epoch+1}/5 | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}%")
    
    _, resnet_test_acc, resnet_y_true, resnet_y_pred, resnet_y_proba = evaluate_epoch(resnet, test_loader, criterion, DEVICE)
    print(f"  >> ResNet-50 Test Accuracy: {resnet_test_acc:.2f}%")
    
    plot_training_curves(resnet_history, save_path=os.path.join(PLOTS_DIR, "resnet50_training_curves.png"))
    
    # ---- Step 4: Train LSTM ----
    print_header("Step 4: Training LSTM on Clinical Features (5 epochs demo)")
    
    lstm = ClinicalLSTM(input_size=10, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer_lstm = torch.optim.Adam(lstm.parameters(), lr=1e-3)
    
    # Create synthetic clinical data
    clinical_train = torch.randn(280, 10)
    clinical_val = torch.randn(60, 10)
    clinical_test = torch.randn(60, 10)
    clinical_labels_train = labels[:280]
    clinical_labels_val = labels[280:340]
    clinical_labels_test = labels[340:]
    
    clinical_train_loader = DataLoader(TensorDataset(clinical_train, clinical_labels_train), batch_size=32, shuffle=True)
    clinical_val_loader = DataLoader(TensorDataset(clinical_val, clinical_labels_val), batch_size=32)
    clinical_test_loader = DataLoader(TensorDataset(clinical_test, clinical_labels_test), batch_size=32)
    
    for epoch in range(5):
        lstm.train()
        epoch_loss, correct, total = 0, 0, 0
        for features, lbls in clinical_train_loader:
            features, lbls = features.to(DEVICE), lbls.to(DEVICE)
            out = lstm(features)
            loss = criterion(out, lbls)
            optimizer_lstm.zero_grad()
            loss.backward()
            optimizer_lstm.step()
            epoch_loss += loss.item() * lbls.size(0)
            _, pred = out.max(1)
            correct += pred.eq(lbls).sum().item()
            total += lbls.size(0)
        print(f"  Epoch {epoch+1}/5 | Loss: {epoch_loss/total:.4f} | Acc: {100*correct/total:.1f}%")
    
    # LSTM test
    lstm.eval()
    lstm_correct, lstm_total = 0, 0
    with torch.no_grad():
        for features, lbls in clinical_test_loader:
            features, lbls = features.to(DEVICE), lbls.to(DEVICE)
            out = lstm(features)
            _, pred = out.max(1)
            lstm_correct += pred.eq(lbls).sum().item()
            lstm_total += lbls.size(0)
    lstm_test_acc = 100 * lstm_correct / lstm_total
    print(f"  >> LSTM Test Accuracy: {lstm_test_acc:.2f}%")
    
    # ---- Step 5: Traditional ML Models ----
    print_header("Step 5: Training Traditional ML Models (SVM, RF, XGBoost)")
    
    # Extract CNN features for ML models
    print("  Extracting features from CNN...")
    cnn.eval()
    train_features, train_labels_arr = [], []
    with torch.no_grad():
        for imgs, lbls in train_loader:
            feats = cnn.extract_features(imgs.to(DEVICE))
            train_features.append(feats.cpu().numpy())
            train_labels_arr.append(lbls.numpy())
    train_features = np.concatenate(train_features)
    train_labels_arr = np.concatenate(train_labels_arr)
    
    test_features, test_labels_arr = [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            feats = cnn.extract_features(imgs.to(DEVICE))
            test_features.append(feats.cpu().numpy())
            test_labels_arr.append(lbls.numpy())
    test_features = np.concatenate(test_features)
    test_labels_arr = np.concatenate(test_labels_arr)
    
    print(f"  Features extracted: train={train_features.shape}, test={test_features.shape}")
    
    # SVM
    print("\n  Training SVM...")
    svm = SVMClassifier()
    svm.fit(train_features, train_labels_arr)
    svm_results = svm.evaluate(test_features, test_labels_arr)
    print(f"  >> SVM Test Accuracy: {svm_results['accuracy']*100:.2f}%")
    
    # Random Forest
    print("\n  Training Random Forest...")
    rf = RandomForestModel()
    rf.fit(train_features, train_labels_arr)
    rf_results = rf.evaluate(test_features, test_labels_arr)
    print(f"  >> Random Forest Test Accuracy: {rf_results['accuracy']*100:.2f}%")
    
    # XGBoost
    print("\n  Training XGBoost...")
    xgb_model = XGBoostModel()
    xgb_model.fit(train_features, train_labels_arr)
    xgb_results = xgb_model.evaluate(test_features, test_labels_arr)
    print(f"  >> XGBoost Test Accuracy: {xgb_results['accuracy']*100:.2f}%")
    
    # ---- Step 6: Evaluation & Comparison ----
    print_header("Step 6: Model Comparison")
    
    from sklearn.metrics import accuracy_score, f1_score
    
    all_results = {
        "Custom CNN": {"accuracy": cnn_test_acc / 100, "f1_score": f1_score(cnn_y_true, cnn_y_pred, average="weighted"), "auc_roc": None},
        "ResNet-50": {"accuracy": resnet_test_acc / 100, "f1_score": f1_score(resnet_y_true, resnet_y_pred, average="weighted"), "auc_roc": None},
        "LSTM": {"accuracy": lstm_test_acc / 100, "f1_score": 0, "auc_roc": None},
        "SVM": svm_results,
        "Random Forest": rf_results,
        "XGBoost": xgb_results,
    }
    
    print(f"\n  {'Model':<20} {'Accuracy':>10} {'F1-Score':>10}")
    print(f"  {'-'*42}")
    for name, res in all_results.items():
        acc = res['accuracy'] * 100
        f1 = res.get('f1_score', 0) * 100 if res.get('f1_score') else 0
        print(f"  {name:<20} {acc:>9.2f}% {f1:>9.2f}%")
    
    # Save confusion matrix for best CNN model
    plot_confusion_matrix(resnet_y_true, resnet_y_pred, 
                         save_path=os.path.join(PLOTS_DIR, "resnet50_confusion_matrix.png"),
                         title="ResNet-50")
    print(f"\n  Confusion matrix saved to {PLOTS_DIR}")
    
    # Save model comparison chart
    plot_model_comparison(all_results, save_path=os.path.join(PLOTS_DIR, "model_comparison.png"))
    print(f"  Model comparison chart saved to {PLOTS_DIR}")
    
    # ---- Step 7: Explainability ----
    print_header("Step 7: Explainable AI (Grad-CAM)")
    
    target_layer = resnet.get_cam_target_layer()
    gradcam = GradCAM(resnet, target_layer)
    
    # Get a sample from test set
    sample_img = next(iter(test_loader))[0][0:1]
    heatmap = gradcam.generate(sample_img, device=DEVICE)
    print(f"  Grad-CAM heatmap generated: shape={heatmap.shape}")
    
    # Save heatmap
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    img_display = sample_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())
    
    import matplotlib.cm as cm_map
    heatmap_colored = cm_map.jet(heatmap)[:, :, :3]
    overlay = np.clip(0.6 * img_display + 0.4 * heatmap_colored, 0, 1)
    
    axes[0].imshow(img_display)
    axes[0].set_title("Input MRI", fontweight="bold")
    axes[0].axis("off")
    
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap", fontweight="bold")
    axes[1].axis("off")
    
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay", fontweight="bold")
    axes[2].axis("off")
    
    plt.suptitle("Grad-CAM Explainability", fontsize=14, fontweight="bold")
    plt.tight_layout()
    gradcam_path = os.path.join(PLOTS_DIR, "gradcam_demo.png")
    plt.savefig(gradcam_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Grad-CAM visualization saved to {gradcam_path}")
    
    # ---- Step 8: Sensitivity & Specificity ----
    print_header("Step 8: Per-Class Sensitivity & Specificity (ResNet-50)")
    
    sens_spec = compute_sensitivity_specificity(resnet_y_true, resnet_y_pred)
    print(f"\n  {'Class':<25} {'Sensitivity':>12} {'Specificity':>12}")
    print(f"  {'-'*50}")
    for cls_name, metrics in sens_spec.items():
        print(f"  {cls_name:<25} {metrics['sensitivity']:>11.4f} {metrics['specificity']:>11.4f}")
    
    # ---- Final Summary ----
    print_header("COMPLETE - All Results Saved")
    print(f"  Results directory: {RESULTS_DIR}")
    print(f"  Plots saved to:   {PLOTS_DIR}")
    print(f"\n  Generated files:")
    for f in os.listdir(PLOTS_DIR):
        fpath = os.path.join(PLOTS_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"    - {f} ({size_kb:.1f} KB)")
    
    print(f"\n  NOTE: This demo used synthetic data.")
    print(f"  For real results, place the Kaggle MRI dataset in:")
    print(f"  {RAW_DATA_DIR}")
    print(f"\n{'='*60}")
    print(f"  Project completed successfully!")
    print(f"{'='*60}")
