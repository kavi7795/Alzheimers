"""
Multi-Modal Fusion Model for Alzheimer's Disease Detection.
Combines MRI image features (CNN) with clinical features (MLP) for improved detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple, Optional

from src.config import NUM_CLASSES, FUSION_CONFIG, RESNET_CONFIG


class ImageBranch(nn.Module):
    """CNN branch for processing MRI images using ResNet-50 backbone."""

    def __init__(self, output_dim: int = FUSION_CONFIG["image_feature_dim"], pretrained: bool = True):
        super(ImageBranch, self).__init__()
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            backbone = models.resnet50(weights=weights)
        else:
            backbone = models.resnet50(weights=None)

        # Remove the final FC layer
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        # Project to desired dimension
        self.projector = nn.Sequential(
            nn.Linear(2048, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.projector(x)
        return x


class ClinicalBranch(nn.Module):
    """MLP branch for processing clinical tabular features."""

    def __init__(self, input_dim: int = FUSION_CONFIG["clinical_feature_dim"],
                 output_dim: int = FUSION_CONFIG["fusion_hidden_dim"],
                 dropout: float = FUSION_CONFIG["dropout_rate"]):
        super(ClinicalBranch, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CrossModalAttention(nn.Module):
    """Cross-modal attention to learn interactions between image and clinical features."""

    def __init__(self, feature_dim: int, num_heads: int = FUSION_CONFIG["attention_heads"]):
        super(CrossModalAttention, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        # Add sequence dimension
        query = query.unsqueeze(1)
        key_value = key_value.unsqueeze(1)
        attended, _ = self.attention(query, key_value, key_value)
        output = self.norm(query + attended)
        return output.squeeze(1)


class MultiModalFusionModel(nn.Module):
    """
    Multi-modal fusion model combining MRI images and clinical data.
    
    Architecture:
        Image Branch (ResNet-50) -> Image Features
        Clinical Branch (MLP)    -> Clinical Features
        Cross-Modal Attention    -> Fused Features
        Classifier               -> Predictions
    
    This model significantly improves early-stage Alzheimer's detection
    by leveraging complementary information from both modalities.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, config: dict = None):
        super(MultiModalFusionModel, self).__init__()
        config = config or FUSION_CONFIG

        fusion_dim = config["fusion_hidden_dim"]

        # Modality-specific branches
        self.image_branch = ImageBranch(output_dim=fusion_dim)
        self.clinical_branch = ClinicalBranch(
            input_dim=config["clinical_feature_dim"], output_dim=fusion_dim
        )

        # Cross-modal attention
        self.img_to_clinical_attention = CrossModalAttention(fusion_dim, config["attention_heads"])
        self.clinical_to_img_attention = CrossModalAttention(fusion_dim, config["attention_heads"])

        # Fusion gate - learned weighting of modalities
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Sigmoid(),
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.BatchNorm1d(fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config["dropout_rate"]),
            nn.Linear(fusion_dim // 2, num_classes),
        )

    def forward(self, image: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        # Extract features from each modality
        img_features = self.image_branch(image)
        clin_features = self.clinical_branch(clinical)

        # Cross-modal attention
        img_attended = self.img_to_clinical_attention(img_features, clin_features)
        clin_attended = self.clinical_to_img_attention(clin_features, img_features)

        # Gated fusion
        combined = torch.cat([img_attended, clin_attended], dim=1)
        gate = self.fusion_gate(combined)
        fused = gate * img_attended + (1 - gate) * clin_attended

        # Classification
        logits = self.classifier(fused)
        return logits

    def extract_features(self, image: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
        """Extract fused features before classification."""
        img_features = self.image_branch(image)
        clin_features = self.clinical_branch(clinical)
        img_attended = self.img_to_clinical_attention(img_features, clin_features)
        clin_attended = self.clinical_to_img_attention(clin_features, img_features)
        combined = torch.cat([img_attended, clin_attended], dim=1)
        gate = self.fusion_gate(combined)
        fused = gate * img_attended + (1 - gate) * clin_attended
        return fused
