"""
LSTM Model for Clinical Sequential Data Analysis.
Processes time-series clinical features for Alzheimer's prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from src.config import NUM_CLASSES, LSTM_CONFIG


class AttentionLayer(nn.Module):
    """
    Self-attention mechanism for LSTM outputs.
    Learns to weight different time steps based on their importance.
    """

    def __init__(self, hidden_size: int):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            lstm_output: LSTM output tensor (batch, seq_len, hidden_size)
            
        Returns:
            context_vector: Weighted sum of LSTM outputs (batch, hidden_size)
            attention_weights: Attention weights (batch, seq_len)
        """
        # Compute attention scores
        scores = self.attention(lstm_output).squeeze(-1)  # (batch, seq_len)
        attention_weights = F.softmax(scores, dim=1)  # (batch, seq_len)

        # Compute weighted sum
        context_vector = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch, 1, seq_len)
            lstm_output  # (batch, seq_len, hidden_size)
        ).squeeze(1)  # (batch, hidden_size)

        return context_vector, attention_weights


class ClinicalLSTM(nn.Module):
    """
    Bidirectional LSTM with attention for clinical data analysis.
    
    Processes sequential clinical measurements (e.g., multiple visits)
    to predict Alzheimer's disease progression.
    
    Architecture:
        Embedding Layer -> Bidirectional LSTM -> Self-Attention -> Classifier
    """

    def __init__(
        self,
        input_size: int = LSTM_CONFIG["input_size"],
        hidden_size: int = LSTM_CONFIG["hidden_size"],
        num_layers: int = LSTM_CONFIG["num_layers"],
        num_classes: int = NUM_CLASSES,
        bidirectional: bool = LSTM_CONFIG["bidirectional"],
        dropout: float = LSTM_CONFIG["dropout"],
    ):
        super(ClinicalLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Input projection layer
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
        )

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Layer normalization after LSTM
        lstm_output_size = hidden_size * self.num_directions
        self.layer_norm = nn.LayerNorm(lstm_output_size)

        # Attention mechanism
        self.attention = AttentionLayer(lstm_output_size)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
               For single-visit data, seq_len=1
            return_attention: If True, also return attention weights
            
        Returns:
            logits: Classification logits (batch, num_classes)
            attention_weights: (optional) Attention weights (batch, seq_len)
        """
        batch_size = x.size(0)

        # Handle single feature vector input (no sequence dimension)
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add sequence dimension: (batch, 1, features)

        # Project input features
        x = self.input_projection(x)  # (batch, seq_len, hidden_size)

        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out: (batch, seq_len, hidden_size * num_directions)

        # Layer normalization
        lstm_out = self.layer_norm(lstm_out)

        # Apply attention
        context, attention_weights = self.attention(lstm_out)

        # Classification
        logits = self.classifier(context)

        if return_attention:
            return logits, attention_weights
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature representation before classifier."""
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.input_projection(x)
        lstm_out, _ = self.lstm(x)
        lstm_out = self.layer_norm(lstm_out)
        context, _ = self.attention(lstm_out)

        return context
