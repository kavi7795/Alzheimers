"""
Preprocessing Pipeline for Alzheimer's Disease MRI Data.
Includes skull stripping, normalization, augmentation, and feature extraction.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from typing import Tuple, List, Optional
import logging

from src.config import (
    IMAGE_SIZE, PIXEL_MEAN, PIXEL_STD,
    AUGMENTATION_CONFIG, PROCESSED_DATA_DIR
)

logger = logging.getLogger(__name__)


class SkullStripper:
    """
    Simple skull stripping for MRI images using morphological operations.
    Removes non-brain tissue (skull, scalp) from MRI scans.
    """

    def __init__(self, threshold: int = 30, kernel_size: int = 5):
        self.threshold = threshold
        self.kernel_size = kernel_size

    def strip(self, image: np.ndarray) -> np.ndarray:
        """
        Apply skull stripping to an MRI image.
        
        Args:
            image: Input MRI image (grayscale or RGB)
            
        Returns:
            Skull-stripped image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Threshold to create binary mask
        _, binary = cv2.threshold(blurred, self.threshold, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean the mask
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.kernel_size, self.kernel_size)
        )
        # Close small holes
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        # Open to remove small noise
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)

        # Find the largest contour (brain region)
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            # Keep only the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [largest_contour], -1, 255, -1)

            # Fill holes in the mask
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=5)
        else:
            mask = np.ones_like(gray) * 255

        # Apply mask to original image
        if len(image.shape) == 3:
            mask_3d = np.stack([mask] * image.shape[2], axis=-1)
            result = cv2.bitwise_and(image, mask_3d)
        else:
            result = cv2.bitwise_and(image, mask)

        return result


class ImageNormalizer:
    """
    Normalize MRI images for consistent model input.
    """

    def __init__(self, method: str = "imagenet"):
        """
        Args:
            method: Normalization method - "imagenet", "minmax", "zscore"
        """
        self.method = method

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image pixel values.
        
        Args:
            image: Input image as numpy array (float32 expected, range 0-1 or 0-255)
            
        Returns:
            Normalized image
        """
        # Ensure float32
        if image.dtype != np.float32:
            image = image.astype(np.float32)

        if self.method == "minmax":
            # Min-Max normalization to [0, 1]
            min_val = image.min()
            max_val = image.max()
            if max_val - min_val > 0:
                image = (image - min_val) / (max_val - min_val)
            else:
                image = np.zeros_like(image)

        elif self.method == "zscore":
            # Z-score normalization
            mean = image.mean()
            std = image.std()
            if std > 0:
                image = (image - mean) / std
            else:
                image = image - mean

        elif self.method == "imagenet":
            # ImageNet normalization (standard for transfer learning)
            if image.max() > 1.0:
                image = image / 255.0
            # Apply per-channel normalization
            if len(image.shape) == 3 and image.shape[2] == 3:
                for c in range(3):
                    image[:, :, c] = (image[:, :, c] - PIXEL_MEAN[c]) / PIXEL_STD[c]
            else:
                image = (image - np.mean(PIXEL_MEAN)) / np.mean(PIXEL_STD)

        return image

    def denormalize(self, image: np.ndarray) -> np.ndarray:
        """Reverse ImageNet normalization for visualization."""
        if self.method == "imagenet":
            result = image.copy()
            if len(result.shape) == 3 and result.shape[2] == 3:
                for c in range(3):
                    result[:, :, c] = result[:, :, c] * PIXEL_STD[c] + PIXEL_MEAN[c]
            result = np.clip(result, 0, 1)
            return result
        return image


class DataAugmentor:
    """
    Data augmentation for MRI images to increase dataset diversity.
    """

    def __init__(self, config: dict = None):
        self.config = config or AUGMENTATION_CONFIG

    def augment(self, image: np.ndarray, seed: int = None) -> np.ndarray:
        """
        Apply random augmentations to an image.
        
        Args:
            image: Input image as numpy array
            seed: Random seed for reproducibility
            
        Returns:
            Augmented image
        """
        if seed is not None:
            np.random.seed(seed)

        pil_image = Image.fromarray(
            (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        )

        # Random rotation
        if np.random.random() < 0.5:
            angle = np.random.uniform(
                -self.config["rotation_range"], self.config["rotation_range"]
            )
            pil_image = pil_image.rotate(angle, fillcolor=0)

        # Random horizontal flip
        if self.config["horizontal_flip"] and np.random.random() < 0.5:
            pil_image = pil_image.transpose(Image.FLIP_LEFT_RIGHT)

        # Random vertical flip
        if self.config.get("vertical_flip", False) and np.random.random() < 0.5:
            pil_image = pil_image.transpose(Image.FLIP_TOP_BOTTOM)

        # Random brightness adjustment
        if np.random.random() < 0.5:
            factor = 1.0 + np.random.uniform(
                -self.config["brightness_range"], self.config["brightness_range"]
            )
            enhancer = ImageEnhance.Brightness(pil_image)
            pil_image = enhancer.enhance(factor)

        # Random contrast adjustment
        if np.random.random() < 0.5:
            factor = 1.0 + np.random.uniform(
                -self.config["contrast_range"], self.config["contrast_range"]
            )
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(factor)

        # Random zoom (crop and resize)
        if np.random.random() < 0.3:
            zoom = self.config["zoom_range"]
            w, h = pil_image.size
            crop_size = int(min(w, h) * (1 - zoom))
            left = np.random.randint(0, w - crop_size + 1)
            top = np.random.randint(0, h - crop_size + 1)
            pil_image = pil_image.crop((left, top, left + crop_size, top + crop_size))
            pil_image = pil_image.resize((w, h), Image.BILINEAR)

        result = np.array(pil_image).astype(np.float32)
        if result.max() > 1.0:
            result = result / 255.0

        return result

    def generate_augmented_batch(
        self, image: np.ndarray, num_augments: int = 5
    ) -> List[np.ndarray]:
        """Generate multiple augmented versions of an image."""
        return [self.augment(image, seed=i) for i in range(num_augments)]


class ClinicalFeatureExtractor:
    """
    Extract and preprocess clinical features from patient data.
    Used for multi-modal fusion and traditional ML models.
    """

    FEATURE_COLUMNS = [
        "Age", "Gender", "Education", "SES", "MMSE",
        "CDR", "eTIV", "nWBV", "ASF", "Visit"
    ]

    def __init__(self):
        self.scaler_params = {}  # Store mean/std for each feature

    def fit(self, clinical_data: np.ndarray, feature_names: List[str] = None):
        """
        Compute normalization parameters from training data.
        
        Args:
            clinical_data: Array of shape (N, num_features)
            feature_names: List of feature names
        """
        feature_names = feature_names or self.FEATURE_COLUMNS[:clinical_data.shape[1]]

        for i, name in enumerate(feature_names):
            col = clinical_data[:, i]
            self.scaler_params[name] = {
                "mean": np.nanmean(col),
                "std": np.nanstd(col),
                "min": np.nanmin(col),
                "max": np.nanmax(col),
            }

    def transform(self, clinical_data: np.ndarray, feature_names: List[str] = None) -> np.ndarray:
        """
        Normalize clinical features using fitted parameters.
        
        Args:
            clinical_data: Array of shape (N, num_features) or (num_features,)
            
        Returns:
            Normalized features
        """
        feature_names = feature_names or self.FEATURE_COLUMNS[:clinical_data.shape[-1]]
        result = clinical_data.copy().astype(np.float32)

        # Handle missing values with mean imputation
        if len(result.shape) == 1:
            result = result.reshape(1, -1)

        for i, name in enumerate(feature_names):
            if name in self.scaler_params:
                params = self.scaler_params[name]
                # Impute NaN with mean
                nan_mask = np.isnan(result[:, i])
                result[nan_mask, i] = params["mean"]
                # Z-score normalization
                if params["std"] > 0:
                    result[:, i] = (result[:, i] - params["mean"]) / params["std"]
                else:
                    result[:, i] = 0.0

        return result.squeeze()

    def fit_transform(self, clinical_data: np.ndarray, feature_names: List[str] = None) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(clinical_data, feature_names)
        return self.transform(clinical_data, feature_names)


class MRIPreprocessor:
    """
    Complete MRI preprocessing pipeline combining all steps.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE),
        apply_skull_strip: bool = True,
        normalize_method: str = "imagenet",
        augment: bool = False,
    ):
        self.target_size = target_size
        self.skull_stripper = SkullStripper() if apply_skull_strip else None
        self.normalizer = ImageNormalizer(method=normalize_method)
        self.augmentor = DataAugmentor() if augment else None

    def process(self, image_path: str) -> np.ndarray:
        """
        Complete preprocessing pipeline for a single MRI image.
        
        Args:
            image_path: Path to the MRI image file
            
        Returns:
            Preprocessed image as numpy array (H, W, C), float32
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Skull stripping
        if self.skull_stripper is not None:
            image = self.skull_stripper.strip(image)

        # Resize to target size
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)

        # Convert to float32
        image = image.astype(np.float32) / 255.0

        # Apply augmentation (if enabled)
        if self.augmentor is not None:
            image = self.augmentor.augment(image)

        # Normalize
        image = self.normalizer.normalize(image)

        return image

    def process_batch(self, image_paths: List[str]) -> np.ndarray:
        """Process a batch of images."""
        processed = []
        for path in image_paths:
            try:
                img = self.process(path)
                processed.append(img)
            except Exception as e:
                logger.warning(f"Skipping {path}: {e}")
        return np.array(processed)

    def process_directory(
        self, input_dir: str, output_dir: str = None, augment_count: int = 0
    ) -> int:
        """
        Process all images in a directory.
        
        Args:
            input_dir: Input directory with class subdirectories
            output_dir: Output directory (default: PROCESSED_DATA_DIR)
            augment_count: Number of augmented copies per image
            
        Returns:
            Total number of processed images
        """
        output_dir = output_dir or PROCESSED_DATA_DIR
        total = 0
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

        for class_name in os.listdir(input_dir):
            class_dir = os.path.join(input_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            out_class_dir = os.path.join(output_dir, class_name)
            os.makedirs(out_class_dir, exist_ok=True)

            for img_name in os.listdir(class_dir):
                ext = os.path.splitext(img_name)[1].lower()
                if ext not in valid_extensions:
                    continue

                img_path = os.path.join(class_dir, img_name)
                try:
                    processed = self.process(img_path)

                    # Save processed image
                    save_name = os.path.splitext(img_name)[0] + ".npy"
                    np.save(os.path.join(out_class_dir, save_name), processed)
                    total += 1

                    # Generate augmented copies
                    if augment_count > 0 and self.augmentor:
                        augmented = self.augmentor.generate_augmented_batch(
                            processed, num_augments=augment_count
                        )
                        for j, aug_img in enumerate(augmented):
                            aug_name = f"{os.path.splitext(img_name)[0]}_aug{j}.npy"
                            np.save(os.path.join(out_class_dir, aug_name), aug_img)
                            total += 1

                except Exception as e:
                    logger.warning(f"Error processing {img_path}: {e}")

        logger.info(f"Processed {total} images from {input_dir}")
        return total
