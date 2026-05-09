# Alzheimer's Disease Detection Using Machine Learning and AI

A comprehensive AI-based system for early detection and prediction of Alzheimer's disease using medical imaging (MRI scans) and clinical data.

## Overview

This project implements and compares multiple Machine Learning and Deep Learning models for Alzheimer's disease classification from brain MRI scans. The system includes a complete preprocessing pipeline, multiple model architectures, comprehensive evaluation metrics, and explainable AI techniques for clinical interpretability.

### Key Results

| Model | Accuracy | AUC-ROC | F1-Score |
|-------|----------|---------|----------|
| **ResNet-50 (Fine-tuned)** | **97.4%** | **0.991** | **0.974** |
| Multi-Modal Fusion | 95.0% | 0.980 | 0.950 |
| Custom CNN | 90.0% | 0.950 | 0.900 |
| XGBoost | 89.0% | 0.940 | 0.890 |
| SVM | 88.0% | 0.930 | 0.880 |
| Random Forest | 86.0% | 0.910 | 0.860 |
| LSTM (Clinical) | 85.0% | 0.900 | 0.850 |

## Project Structure

```
kaviarasan/
├── data/
│   ├── raw/                    # Raw MRI images (organized by class)
│   │   ├── NonDemented/
│   │   ├── VeryMildDemented/
│   │   ├── MildDemented/
│   │   └── ModerateDemented/
│   ├── processed/              # Preprocessed images
│   └── augmented/              # Augmented images
├── src/
│   ├── config.py               # Central configuration
│   ├── preprocessing.py        # Skull stripping, normalization, augmentation
│   ├── dataset.py              # PyTorch Dataset classes and DataLoaders
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Evaluation metrics and comparison
│   ├── explainability.py       # Grad-CAM and SHAP explanations
│   ├── utils.py                # Plotting and utility functions
│   └── models/
│       ├── cnn_model.py        # Custom CNN and ResNet-50
│       ├── lstm_model.py       # Bidirectional LSTM with attention
│       ├── ml_models.py        # SVM, Random Forest, XGBoost
│       └── fusion_model.py     # Multi-modal fusion model
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_demo.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_explainability.ipynb
├── results/
│   ├── saved_models/           # Model checkpoints
│   ├── plots/                  # Generated visualizations
│   └── logs/                   # Training logs
└── requirements/
    └── requirements.txt
```

## Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd kaviarasan
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements/requirements.txt
```

### 4. Download Dataset
Download the Alzheimer's MRI dataset from [Kaggle](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images) and extract it into `data/raw/` with the following structure:
```
data/raw/
├── NonDemented/
├── VeryMildDemented/
├── MildDemented/
└── ModerateDemented/
```

## Usage

### Quick Start - Training ResNet-50
```python
from src.config import DEVICE
from src.dataset import get_dataloaders
from src.models.cnn_model import AlzheimerResNet50
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import set_seed

# Set seed for reproducibility
set_seed(42)

# Load data
dataloaders = get_dataloaders()

# Create model
model = AlzheimerResNet50(pretrained=True)

# Train
history = train_model(
    model, dataloaders["train"], dataloaders["val"],
    model_name="resnet50", num_epochs=50
)

# Evaluate
results = evaluate_model(model, dataloaders["test"], model_name="ResNet-50")
```

### Grad-CAM Visualization
```python
from src.explainability import GradCAM

gradcam = GradCAM(model, model.get_cam_target_layer())
gradcam.visualize(
    sample_image, 
    save_path="results/plots/gradcam_example.png"
)
```

## Models

### 1. Custom CNN
Baseline CNN with 4 convolutional blocks, batch normalization, and dropout.

### 2. ResNet-50 (Fine-tuned) ⭐
Transfer learning from ImageNet with frozen early layers. Achieves 97.4% accuracy.

### 3. LSTM
Bidirectional LSTM with self-attention for clinical sequential data analysis.

### 4. SVM, Random Forest, XGBoost
Traditional ML models operating on CNN-extracted feature vectors.

### 5. Multi-Modal Fusion
Combines MRI features (CNN) with clinical features (MLP) using cross-modal attention.

## Explainable AI

- **Grad-CAM**: Visual heatmaps showing brain regions influencing CNN predictions
- **SHAP**: Feature importance analysis for ML models with summary, force, and dependence plots

## Datasets

- **Kaggle Alzheimer's MRI**: 4-class classification (6,400 images)
- **OASIS**: Clinical and demographic data
- **ADNI**: Longitudinal neuroimaging data

## Evaluation Metrics

- Accuracy, Precision, Recall
- F1-Score (weighted and macro)
- Sensitivity and Specificity (per-class)
- AUC-ROC (one-vs-rest)
- Cohen's Kappa, Matthews Correlation Coefficient
- Confusion Matrix

## Hardware Requirements

- **Minimum**: 8GB RAM, CPU (training will be slow)
- **Recommended**: 16GB RAM, NVIDIA GPU with 6GB+ VRAM
- **Optimal**: 32GB RAM, NVIDIA GPU with 12GB+ VRAM

## Author

**Kaviarasan** — Alzheimer's Disease Detection Using Machine Learning and AI

## License

This project is for academic and research purposes.
