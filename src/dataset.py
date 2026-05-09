"""
Dataset classes for Alzheimer's Disease MRI data.
Supports loading from Kaggle dataset format and OASIS clinical data.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from typing import Tuple, Optional, Dict, List
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
import logging

from src.config import (
    IMAGE_SIZE, PIXEL_MEAN, PIXEL_STD,
    CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    BATCH_SIZE, RANDOM_SEED, RAW_DATA_DIR,
    AUGMENTATION_CONFIG
)

logger = logging.getLogger(__name__)


def get_train_transforms() -> transforms.Compose:
    """Get training data transforms with augmentation."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=AUGMENTATION_CONFIG["rotation_range"]),
        transforms.ColorJitter(
            brightness=AUGMENTATION_CONFIG["brightness_range"],
            contrast=AUGMENTATION_CONFIG["contrast_range"],
        ),
        transforms.RandomAffine(
            degrees=0,
            scale=(1 - AUGMENTATION_CONFIG["zoom_range"], 1 + AUGMENTATION_CONFIG["zoom_range"]),
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=PIXEL_MEAN, std=PIXEL_STD),
    ])


def get_val_transforms() -> transforms.Compose:
    """Get validation/test data transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=PIXEL_MEAN, std=PIXEL_STD),
    ])


class AlzheimerMRIDataset(Dataset):
    """
    PyTorch Dataset for Alzheimer's MRI classification.
    Expects data organized in class subdirectories:
        data/raw/
            NonDemented/
            VeryMildDemented/
            MildDemented/
            ModerateDemented/
    """

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: transforms.Compose = None,
    ):
        """
        Args:
            image_paths: List of paths to MRI images
            labels: List of integer class labels
            transform: Torchvision transforms to apply
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or get_val_transforms()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_distribution(self) -> Dict[str, int]:
        """Get the distribution of classes in the dataset."""
        dist = {}
        for label in self.labels:
            class_name = CLASS_NAMES[label]
            dist[class_name] = dist.get(class_name, 0) + 1
        return dist


class MultiModalDataset(Dataset):
    """
    Multi-modal dataset combining MRI images with clinical features.
    Used for the fusion model that processes both modalities.
    """

    def __init__(
        self,
        image_paths: List[str],
        clinical_features: np.ndarray,
        labels: List[int],
        transform: transforms.Compose = None,
    ):
        """
        Args:
            image_paths: List of paths to MRI images
            clinical_features: Array of clinical features (N, num_features)
            labels: List of integer class labels
            transform: Torchvision transforms for images
        """
        self.image_paths = image_paths
        self.clinical_features = clinical_features.astype(np.float32)
        self.labels = labels
        self.transform = transform or get_val_transforms()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        # Load and transform image
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)

        # Get clinical features
        clinical = torch.tensor(self.clinical_features[idx], dtype=torch.float32)

        return image, clinical, self.labels[idx]


def load_dataset_from_directory(
    data_dir: str = None,
    class_names: List[str] = None,
) -> Tuple[List[str], List[int]]:
    """
    Load image paths and labels from a directory with class subdirectories.
    
    Args:
        data_dir: Root directory containing class subdirectories
        class_names: List of class directory names
        
    Returns:
        Tuple of (image_paths, labels)
    """
    data_dir = data_dir or RAW_DATA_DIR
    class_names = class_names or CLASS_NAMES
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

    image_paths = []
    labels = []

    for class_name in class_names:
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            logger.warning(f"Class directory not found: {class_dir}")
            continue

        class_idx = CLASS_TO_IDX[class_name]

        for img_name in sorted(os.listdir(class_dir)):
            ext = os.path.splitext(img_name)[1].lower()
            if ext in valid_extensions:
                image_paths.append(os.path.join(class_dir, img_name))
                labels.append(class_idx)

    logger.info(f"Loaded {len(image_paths)} images from {data_dir}")
    return image_paths, labels


def create_data_splits(
    image_paths: List[str],
    labels: List[int],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> Dict[str, Tuple[List[str], List[int]]]:
    """
    Split dataset into train, validation, and test sets with stratification.
    
    Args:
        image_paths: List of image file paths
        labels: List of integer labels
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with 'train', 'val', 'test' keys, each containing
        (image_paths, labels) tuple
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"

    # First split: separate test set
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        image_paths, labels,
        test_size=test_ratio,
        stratify=labels,
        random_state=seed,
    )

    # Second split: separate train and validation
    relative_val_ratio = val_ratio / (train_ratio + val_ratio)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels,
        test_size=relative_val_ratio,
        stratify=train_val_labels,
        random_state=seed,
    )

    splits = {
        "train": (train_paths, train_labels),
        "val": (val_paths, val_labels),
        "test": (test_paths, test_labels),
    }

    for split_name, (paths, lbls) in splits.items():
        logger.info(f"{split_name}: {len(paths)} samples")

    return splits


def create_weighted_sampler(labels: List[int]) -> WeightedRandomSampler:
    """
    Create a weighted sampler to handle class imbalance.
    Oversamples minority classes during training.
    
    Args:
        labels: List of integer class labels
        
    Returns:
        WeightedRandomSampler instance
    """
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in labels]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True,
    )


def get_dataloaders(
    data_dir: str = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 4,
    use_weighted_sampling: bool = True,
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test DataLoaders.
    
    Args:
        data_dir: Root data directory
        batch_size: Batch size for DataLoader
        num_workers: Number of worker processes
        use_weighted_sampling: Whether to use weighted sampling for class balance
        
    Returns:
        Dictionary with 'train', 'val', 'test' DataLoaders
    """
    # Load dataset
    image_paths, labels = load_dataset_from_directory(data_dir)

    if len(image_paths) == 0:
        raise ValueError(
            f"No images found in {data_dir or RAW_DATA_DIR}. "
            f"Expected subdirectories: {CLASS_NAMES}"
        )

    # Create splits
    splits = create_data_splits(image_paths, labels)

    # Create datasets with appropriate transforms
    train_dataset = AlzheimerMRIDataset(
        *splits["train"], transform=get_train_transforms()
    )
    val_dataset = AlzheimerMRIDataset(
        *splits["val"], transform=get_val_transforms()
    )
    test_dataset = AlzheimerMRIDataset(
        *splits["test"], transform=get_val_transforms()
    )

    # Create samplers
    train_sampler = None
    train_shuffle = True
    if use_weighted_sampling:
        train_sampler = create_weighted_sampler(splits["train"][1])
        train_shuffle = False  # Sampler handles shuffling

    # Create DataLoaders
    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=train_shuffle,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }

    # Log class distributions
    for split_name in ["train", "val", "test"]:
        dataset = dataloaders[split_name].dataset
        dist = dataset.get_class_distribution()
        logger.info(f"{split_name} distribution: {dist}")

    return dataloaders


def extract_features_with_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract feature vectors from images using a pre-trained model.
    Used as input for traditional ML classifiers (SVM, RF, XGBoost).
    
    Args:
        model: Pre-trained feature extraction model
        dataloader: DataLoader providing images
        device: Torch device
        
    Returns:
        Tuple of (features array, labels array)
    """
    model.eval()
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            features = model(images)
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_features), np.concatenate(all_labels)
