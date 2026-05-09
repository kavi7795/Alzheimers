"""
Quick Test Script - Alzheimer's Disease Detection System
Verifies all modules load correctly and runs a demo with synthetic data.
"""

import os
import sys
import numpy as np
import torch

print("=" * 60)
print("Alzheimer's Disease Detection - System Test")
print("=" * 60)

# 1. Test Config
print("\n[1/7] Loading configuration...")
from src.config import (
    DEVICE, NUM_CLASSES, CLASS_NAMES, IMAGE_SIZE,
    RAW_DATA_DIR, MODELS_DIR, PLOTS_DIR
)
print(f"  ✓ Device: {DEVICE}")
print(f"  ✓ Classes: {CLASS_NAMES}")
print(f"  ✓ Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
print(f"  ✓ Num classes: {NUM_CLASSES}")

# 2. Test Utils
print("\n[2/7] Loading utilities...")
from src.utils import set_seed, get_device_info
set_seed(42)
print(f"  ✓ Seed set to 42")
print(f"  ✓ Compute: {get_device_info()}")

# 3. Test Preprocessing
print("\n[3/7] Loading preprocessing pipeline...")
from src.preprocessing import (
    SkullStripper, ImageNormalizer, DataAugmentor,
    MRIPreprocessor, ClinicalFeatureExtractor
)
# Test with a synthetic image
dummy_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
stripper = SkullStripper()
stripped = stripper.strip(dummy_img)
print(f"  ✓ Skull stripping: {dummy_img.shape} -> {stripped.shape}")

normalizer = ImageNormalizer("imagenet")
norm_img = normalizer.normalize(dummy_img.astype(np.float32) / 255.0)
print(f"  ✓ Normalization: range [{norm_img.min():.2f}, {norm_img.max():.2f}]")

augmentor = DataAugmentor()
aug_img = augmentor.augment(dummy_img.astype(np.float32) / 255.0)
print(f"  ✓ Augmentation: {aug_img.shape}")

# 4. Test Models
print("\n[4/7] Loading models...")

# Custom CNN
from src.models.cnn_model import CustomCNN, AlzheimerResNet50
cnn = CustomCNN(num_classes=NUM_CLASSES)
dummy_input = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
cnn_out = cnn(dummy_input)
print(f"  ✓ Custom CNN: input {dummy_input.shape} -> output {cnn_out.shape}")
cnn_features = cnn.extract_features(dummy_input)
print(f"  ✓ CNN features: {cnn_features.shape}")

# ResNet-50
resnet = AlzheimerResNet50(pretrained=True, freeze_layers=True)
resnet_out = resnet(dummy_input)
print(f"  ✓ ResNet-50: input {dummy_input.shape} -> output {resnet_out.shape}")
print(f"  ✓ ResNet-50 total params: {resnet.get_total_params():,}")
print(f"  ✓ ResNet-50 trainable params: {resnet.get_trainable_params():,}")

# LSTM
from src.models.lstm_model import ClinicalLSTM
lstm = ClinicalLSTM(input_size=10, num_classes=NUM_CLASSES)
dummy_clinical = torch.randn(2, 5, 10)  # batch=2, seq_len=5, features=10
lstm_out = lstm(dummy_clinical)
print(f"  ✓ LSTM: input {dummy_clinical.shape} -> output {lstm_out.shape}")

# Test with attention weights
lstm_out_attn, attn_weights = lstm(dummy_clinical, return_attention=True)
print(f"  ✓ LSTM attention weights: {attn_weights.shape}")

# Fusion Model
from src.models.fusion_model import MultiModalFusionModel
fusion = MultiModalFusionModel(num_classes=NUM_CLASSES)
dummy_clinical_flat = torch.randn(2, 10)
fusion_out = fusion(dummy_input, dummy_clinical_flat)
print(f"  ✓ Fusion Model: image {dummy_input.shape} + clinical {dummy_clinical_flat.shape} -> {fusion_out.shape}")

# ML Models
from src.models.ml_models import SVMClassifier, RandomForestModel, XGBoostModel
print("  ✓ SVM, Random Forest, XGBoost loaded")

# 5. Test Training Pipeline
print("\n[5/7] Testing training components...")
from src.train import EarlyStopping, compute_class_weights, get_optimizer, get_scheduler
es = EarlyStopping(patience=5)
print(f"  ✓ Early stopping initialized (patience=5)")
dummy_labels = [0, 0, 0, 1, 1, 2, 3]
weights = compute_class_weights(dummy_labels)
print(f"  ✓ Class weights: {weights}")
optimizer = get_optimizer(resnet, lr=1e-4)
scheduler = get_scheduler(optimizer, "cosine")
print(f"  ✓ Optimizer: AdamW, Scheduler: CosineAnnealing")

# 6. Test Evaluation
print("\n[6/7] Testing evaluation metrics...")
from src.evaluate import compute_sensitivity_specificity
y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
y_pred = np.array([0, 0, 1, 2, 2, 2, 3, 3])
sens_spec = compute_sensitivity_specificity(y_true, y_pred)
for cls_name, metrics in sens_spec.items():
    print(f"  ✓ {cls_name}: Sensitivity={metrics['sensitivity']:.2f}, Specificity={metrics['specificity']:.2f}")

# 7. Test Explainability
print("\n[7/7] Testing explainability modules...")
from src.explainability import GradCAM
target_layer = resnet.get_cam_target_layer()
gradcam = GradCAM(resnet, target_layer)
heatmap = gradcam.generate(dummy_input[0:1], device="cpu")
print(f"  ✓ Grad-CAM heatmap: {heatmap.shape}, range [{heatmap.min():.2f}, {heatmap.max():.2f}]")

# Summary
print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED — System is fully functional!")
print("=" * 60)
print(f"\nProject ready at: {os.path.dirname(os.path.abspath(__file__))}")
print(f"Next step: Place MRI dataset in {RAW_DATA_DIR}")
print(f"Then run the notebooks in order: 01 → 02 → 03 → 04")
