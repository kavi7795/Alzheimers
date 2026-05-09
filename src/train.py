"""
Training Pipeline for Alzheimer's Disease Detection Models.
Supports CNN, ResNet-50, LSTM, and Multi-Modal Fusion models.
"""

import os
import time
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from src.config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY, MOMENTUM,
    LR_SCHEDULER, LR_STEP_SIZE, LR_GAMMA, LR_PATIENCE,
    EARLY_STOPPING_PATIENCE, EARLY_STOPPING_MIN_DELTA,
    MODELS_DIR, NUM_CLASSES
)
from src.utils import save_model, plot_training_curves

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""

    def __init__(self, patience: int = EARLY_STOPPING_PATIENCE, min_delta: float = EARLY_STOPPING_MIN_DELTA):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop


def get_optimizer(model: nn.Module, lr: float = LEARNING_RATE, weight_decay: float = WEIGHT_DECAY) -> optim.Optimizer:
    """Create Adam optimizer with weight decay."""
    return optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)


def get_scheduler(optimizer: optim.Optimizer, scheduler_type: str = LR_SCHEDULER):
    """Create learning rate scheduler."""
    if scheduler_type == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)
    elif scheduler_type == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)
    elif scheduler_type == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=LR_GAMMA, patience=LR_PATIENCE)
    return None


def train_one_epoch(model, dataloader, criterion, optimizer, device, is_fusion: bool = False):
    """Train model for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Training", leave=False):
        if is_fusion:
            images, clinical, labels = batch
            images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)
            outputs = model(images, clinical)
        else:
            images, labels = batch
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, dataloader, criterion, device, is_fusion: bool = False):
    """Validate model on validation/test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Validating", leave=False):
        if is_fusion:
            images, clinical, labels = batch
            images, clinical, labels = images.to(device), clinical.to(device), labels.to(device)
            outputs = model(images, clinical)
        else:
            images, labels = batch
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

        loss = criterion(outputs, labels)
        running_loss += loss.item() * labels.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str = "model",
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    device: torch.device = DEVICE,
    is_fusion: bool = False,
    class_weights: torch.Tensor = None,
) -> Dict[str, List[float]]:
    """
    Complete training pipeline for a deep learning model.
    
    Args:
        model: PyTorch model to train
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        model_name: Name for saving checkpoints
        num_epochs: Maximum number of epochs
        learning_rate: Initial learning rate
        device: Compute device
        is_fusion: Whether the model is a multi-modal fusion model
        class_weights: Optional class weights for weighted loss
        
    Returns:
        Training history dictionary
    """
    model = model.to(device)

    # Loss function with optional class weights
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer and scheduler
    optimizer = get_optimizer(model, lr=learning_rate)
    scheduler = get_scheduler(optimizer)
    early_stopping = EarlyStopping()

    # Training history
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_path = os.path.join(MODELS_DIR, f"{model_name}_best.pth")

    logger.info(f"\n{'='*60}")
    logger.info(f"Training {model_name} on {device}")
    logger.info(f"{'='*60}")

    for epoch in range(num_epochs):
        start_time = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, is_fusion)

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, is_fusion)

        # Update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Learning rate scheduling
        if scheduler:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_model(model, best_model_path, optimizer, epoch,
                      {"val_acc": val_acc, "val_loss": val_loss})
            logger.info(f"  ★ New best model saved (Val Acc: {val_acc:.2f}%)")

        # Early stopping
        if early_stopping(val_loss):
            logger.info(f"\nEarly stopping triggered at epoch {epoch+1}")
            break

    # Plot training curves
    plot_training_curves(history, save_path=os.path.join(MODELS_DIR, f"{model_name}_curves.png"))

    logger.info(f"\nTraining complete. Best Val Accuracy: {best_val_acc:.2f}%")
    logger.info(f"Best model saved to: {best_model_path}")

    return history


def compute_class_weights(labels: List[int], num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced datasets."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    total = counts.sum()
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)
