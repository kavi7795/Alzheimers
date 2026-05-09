"""
CNN Models for Alzheimer's Disease Detection.
Includes a custom CNN baseline and fine-tuned ResNet-50.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Optional

from src.config import NUM_CLASSES, CNN_CONFIG, RESNET_CONFIG, IMAGE_SIZE


class CustomCNN(nn.Module):
    """
    Custom CNN architecture for Alzheimer's MRI classification.
    Serves as a baseline deep learning model.
    
    Architecture:
        4 Convolutional blocks (Conv -> BatchNorm -> ReLU -> MaxPool)
        Global Average Pooling
        Fully Connected classifier with dropout
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = 3,
        dropout_rate: float = CNN_CONFIG["dropout_rate"],
    ):
        super(CustomCNN, self).__init__()

        filters = CNN_CONFIG["num_filters"]
        ks = CNN_CONFIG["kernel_size"]
        ps = CNN_CONFIG["pool_size"]

        # Convolutional blocks
        self.features = nn.Sequential(
            # Block 1: 224x224 -> 112x112
            nn.Conv2d(in_channels, filters[0], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[0], filters[0], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=ps, stride=ps),
            nn.Dropout2d(0.25),

            # Block 2: 112x112 -> 56x56
            nn.Conv2d(filters[0], filters[1], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[1], filters[1], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=ps, stride=ps),
            nn.Dropout2d(0.25),

            # Block 3: 56x56 -> 28x28
            nn.Conv2d(filters[1], filters[2], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[2]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[2], filters[2], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=ps, stride=ps),
            nn.Dropout2d(0.25),

            # Block 4: 28x28 -> 14x14
            nn.Conv2d(filters[2], filters[3], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[3]),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters[3], filters[3], kernel_size=ks, padding=1),
            nn.BatchNorm2d(filters[3]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=ps, stride=ps),
            nn.Dropout2d(0.25),
        )

        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(filters[3], 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature vectors before the classifier."""
        x = self.features(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return x


class AlzheimerResNet50(nn.Module):
    """
    Fine-tuned ResNet-50 for Alzheimer's Disease classification.
    Uses transfer learning from ImageNet pre-trained weights.
    
    This is the best-performing model, targeting:
        - 97.4% accuracy
        - 0.991 AUC-ROC
    
    Strategy:
        1. Load pre-trained ResNet-50
        2. Freeze early layers (conv1 through layer2)
        3. Fine-tune layer3, layer4, and custom classifier
        4. Replace final FC with task-specific head
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = RESNET_CONFIG["pretrained"],
        freeze_layers: bool = RESNET_CONFIG["freeze_layers"],
        dropout_rate: float = RESNET_CONFIG["dropout_rate"],
        fc_hidden_size: int = RESNET_CONFIG["fc_hidden_size"],
    ):
        super(AlzheimerResNet50, self).__init__()

        # Load pre-trained ResNet-50
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            self.backbone = models.resnet50(weights=weights)
        else:
            self.backbone = models.resnet50(weights=None)

        # Freeze early layers for transfer learning
        if freeze_layers:
            self._freeze_layers()

        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features

        # Replace the final fully connected layer with custom classifier
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, fc_hidden_size),
            nn.BatchNorm1d(fc_hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_hidden_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, num_classes),
        )

        # Feature extractor (for traditional ML models and fusion)
        self._feature_extractor = None

    def _freeze_layers(self):
        """Freeze early layers of ResNet-50."""
        unfreeze_from = RESNET_CONFIG["unfreeze_from"]
        freeze = True

        for name, param in self.backbone.named_parameters():
            if unfreeze_from in name:
                freeze = False
            param.requires_grad = not freeze

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract 2048-dimensional feature vectors from the penultimate layer.
        Used for traditional ML classifiers and multi-modal fusion.
        """
        # Forward through all layers except FC
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)

        return x

    def get_cam_target_layer(self):
        """Get the target layer for Grad-CAM visualization."""
        return self.backbone.layer4[-1]

    def unfreeze_all(self):
        """Unfreeze all layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_trainable_params(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())


def get_cnn_model(model_name: str = "resnet50", **kwargs) -> nn.Module:
    """
    Factory function to create CNN models.
    
    Args:
        model_name: "custom_cnn" or "resnet50"
        **kwargs: Additional arguments passed to the model constructor
        
    Returns:
        CNN model instance
    """
    models_dict = {
        "custom_cnn": CustomCNN,
        "resnet50": AlzheimerResNet50,
    }

    if model_name not in models_dict:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(models_dict.keys())}")

    return models_dict[model_name](**kwargs)
