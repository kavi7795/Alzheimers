"""
Configuration file for Alzheimer's Disease Detection System.
Contains all hyperparameters, paths, and settings.
"""

import os
import torch

# =============================================================================
# Project Paths
# =============================================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
AUGMENTED_DATA_DIR = os.path.join(DATA_DIR, "augmented")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "saved_models")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")

# Create directories if they don't exist
for dir_path in [PROCESSED_DATA_DIR, AUGMENTED_DATA_DIR, MODELS_DIR, PLOTS_DIR, LOGS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# =============================================================================
# Dataset Configuration
# =============================================================================
# Alzheimer's MRI Classification Classes
CLASS_NAMES = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented"
]
NUM_CLASSES = len(CLASS_NAMES)

# Class label mapping
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# =============================================================================
# Image Configuration
# =============================================================================
IMAGE_SIZE = 224          # Input image size (224x224 for ResNet)
IMAGE_CHANNELS = 3        # RGB channels
PIXEL_MEAN = [0.485, 0.456, 0.406]  # ImageNet mean
PIXEL_STD = [0.229, 0.224, 0.225]   # ImageNet std

# =============================================================================
# Training Hyperparameters
# =============================================================================
# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# General training settings
BATCH_SIZE = 32
NUM_EPOCHS = 3             # Set to 50 for GPU; 3 for CPU test runs
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
MOMENTUM = 0.9

# Learning rate scheduler
LR_SCHEDULER = "cosine"   # Options: "step", "cosine", "plateau"
LR_STEP_SIZE = 10
LR_GAMMA = 0.1
LR_PATIENCE = 5           # For ReduceLROnPlateau

# Early stopping
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 1e-4

# =============================================================================
# Model-Specific Configurations
# =============================================================================
# CNN Configuration
CNN_CONFIG = {
    "dropout_rate": 0.5,
    "num_filters": [32, 64, 128, 256],
    "kernel_size": 3,
    "pool_size": 2,
}

# ResNet-50 Configuration
RESNET_CONFIG = {
    "pretrained": True,
    "freeze_layers": True,       # Freeze early layers for transfer learning
    "unfreeze_from": "layer3",   # Unfreeze from this layer onwards
    "dropout_rate": 0.3,
    "fc_hidden_size": 512,
}

# LSTM Configuration
LSTM_CONFIG = {
    "input_size": 10,        # Number of clinical features
    "hidden_size": 128,
    "num_layers": 2,
    "bidirectional": True,
    "dropout": 0.3,
}

# SVM Configuration
SVM_CONFIG = {
    "kernel": "rbf",
    "C": 10.0,
    "gamma": "scale",
    "probability": True,
}

# Random Forest Configuration
RF_CONFIG = {
    "n_estimators": 500,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "n_jobs": -1,
}

# XGBoost Configuration
XGBOOST_CONFIG = {
    "n_estimators": 500,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "eval_metric": "mlogloss",
    "use_label_encoder": False,
}

# Multi-Modal Fusion Configuration
FUSION_CONFIG = {
    "image_feature_dim": 512,    # From ResNet backbone
    "clinical_feature_dim": 10,  # Number of clinical features
    "fusion_hidden_dim": 256,
    "dropout_rate": 0.4,
    "attention_heads": 4,
}

# =============================================================================
# Data Augmentation Configuration
# =============================================================================
AUGMENTATION_CONFIG = {
    "rotation_range": 15,
    "horizontal_flip": True,
    "vertical_flip": False,
    "brightness_range": 0.2,
    "contrast_range": 0.2,
    "zoom_range": 0.1,
    "noise_std": 0.01,
}

# =============================================================================
# Clinical Features (for OASIS/ADNI datasets)
# =============================================================================
CLINICAL_FEATURES = [
    "Age",
    "Gender",
    "Education",
    "SES",            # Socioeconomic Status
    "MMSE",           # Mini-Mental State Examination
    "CDR",            # Clinical Dementia Rating
    "eTIV",           # Estimated Total Intracranial Volume
    "nWBV",           # Normalized Whole Brain Volume
    "ASF",            # Atlas Scaling Factor
    "Visit",          # Visit number
]

# =============================================================================
# Evaluation Configuration
# =============================================================================
EVAL_CONFIG = {
    "average": "weighted",  # For multi-class metrics
    "roc_average": "macro",
    "confidence_interval": 0.95,
}

# =============================================================================
# Random Seeds for Reproducibility
# =============================================================================
RANDOM_SEED = 42
