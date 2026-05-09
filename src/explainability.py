"""
Explainable AI (XAI) for Alzheimer's Disease Detection.
Implements Grad-CAM for CNN visualization and SHAP for feature importance.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from typing import Optional, List, Tuple
import logging

from src.config import (
    DEVICE, CLASS_NAMES, PIXEL_MEAN, PIXEL_STD,
    IMAGE_SIZE, PLOTS_DIR
)

logger = logging.getLogger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    Generates visual explanations showing which regions of MRI scans
    the CNN focuses on when making predictions.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        """
        Args:
            model: Trained CNN model
            target_layer: Layer to compute Grad-CAM for (e.g., last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int = None,
        device: torch.device = DEVICE,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for an input image.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Class index to visualize (None = predicted class)
            device: Compute device
            
        Returns:
            Heatmap as numpy array (H, W) in range [0, 1]
        """
        self.model.eval()
        input_tensor = input_tensor.to(device)

        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for target class
        target_score = output[0, target_class]
        target_score.backward()

        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)

        # Weighted combination of activation maps
        heatmap = torch.zeros(activations.shape[1:], device=device)
        for i, w in enumerate(weights):
            heatmap += w * activations[i]

        # ReLU to keep only positive influences
        heatmap = F.relu(heatmap)

        # Normalize to [0, 1]
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        # Resize to input image size
        heatmap = heatmap.cpu().numpy()
        heatmap = np.uint8(255 * heatmap)

        # Resize using PIL
        heatmap_pil = Image.fromarray(heatmap).resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        )
        heatmap = np.array(heatmap_pil).astype(np.float32) / 255.0

        return heatmap

    def visualize(
        self,
        input_tensor: torch.Tensor,
        target_class: int = None,
        original_image: np.ndarray = None,
        save_path: str = None,
        title: str = None,
        device: torch.device = DEVICE,
    ) -> np.ndarray:
        """
        Generate and visualize Grad-CAM overlay on the original image.
        
        Args:
            input_tensor: Preprocessed input tensor
            target_class: Class to visualize
            original_image: Original image for overlay (H, W, 3) in [0, 1]
            save_path: Path to save the visualization
            title: Plot title
            device: Compute device
            
        Returns:
            Overlay image as numpy array
        """
        # Generate heatmap
        heatmap = self.generate(input_tensor, target_class, device)

        # Get prediction info
        self.model.eval()
        with torch.no_grad():
            inp = input_tensor.to(device)
            if inp.dim() == 3:
                inp = inp.unsqueeze(0)
            output = self.model(inp)
            probs = F.softmax(output, dim=1)[0]
            pred_class = probs.argmax().item()
            pred_prob = probs[pred_class].item()

        # Denormalize input for visualization if no original provided
        if original_image is None:
            img = input_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            for c in range(3):
                img[:, :, c] = img[:, :, c] * PIXEL_STD[c] + PIXEL_MEAN[c]
            original_image = np.clip(img, 0, 1)

        # Create colored heatmap
        heatmap_colored = cm.jet(heatmap)[:, :, :3]

        # Overlay
        overlay = 0.6 * original_image + 0.4 * heatmap_colored
        overlay = np.clip(overlay, 0, 1)

        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(original_image)
        axes[0].set_title("Original MRI", fontsize=13, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title("Grad-CAM Heatmap", fontsize=13, fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title(
            f"Overlay\nPredicted: {CLASS_NAMES[pred_class]} ({pred_prob:.1%})",
            fontsize=13, fontweight="bold"
        )
        axes[2].axis("off")

        if title:
            fig.suptitle(title, fontsize=15, fontweight="bold", y=1.02)

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Grad-CAM saved to {save_path}")

        plt.close()
        return overlay


class SHAPExplainer:
    """
    SHAP (SHapley Additive exPlanations) for feature importance analysis.
    Used for traditional ML models (SVM, Random Forest, XGBoost).
    """

    def __init__(self, model, feature_names: List[str] = None):
        """
        Args:
            model: Trained sklearn/xgboost model (must have predict/predict_proba)
            feature_names: List of feature names
        """
        self.model = model
        self.feature_names = feature_names
        self.explainer = None

    def fit(self, X_background: np.ndarray):
        """
        Initialize SHAP explainer with background data.
        
        Args:
            X_background: Background dataset for SHAP (subset of training data)
        """
        try:
            import shap
            # Use TreeExplainer for tree-based models, KernelExplainer otherwise
            model_type = type(self.model).__name__
            if model_type in ["RandomForestClassifier", "XGBClassifier", "GradientBoostingClassifier"]:
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # Use KernelExplainer for SVM and other models
                background = shap.sample(X_background, min(100, len(X_background)))
                self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
            logger.info(f"SHAP explainer initialized for {model_type}")
        except ImportError:
            logger.error("SHAP library not installed. Run: pip install shap")
            raise

    def explain(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for input samples.
        
        Args:
            X: Input features (N, num_features)
            
        Returns:
            SHAP values array
        """
        if self.explainer is None:
            raise RuntimeError("Call fit() first to initialize the explainer.")
        return self.explainer.shap_values(X)

    def plot_summary(self, X: np.ndarray, save_path: str = None):
        """Generate SHAP summary plot showing feature importance."""
        import shap

        shap_values = self.explain(X)

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, X,
            feature_names=self.feature_names,
            show=False,
            plot_type="bar"
        )
        plt.title("SHAP Feature Importance", fontsize=15, fontweight="bold")
        plt.tight_layout()

        save_path = save_path or os.path.join(PLOTS_DIR, "shap_summary.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP summary plot saved to {save_path}")

    def plot_force(self, X_single: np.ndarray, save_path: str = None):
        """Generate SHAP force plot for a single prediction."""
        import shap

        if X_single.ndim == 1:
            X_single = X_single.reshape(1, -1)

        shap_values = self.explain(X_single)

        plt.figure(figsize=(14, 4))
        if isinstance(shap_values, list):
            # Multi-class
            predicted_class = self.model.predict(X_single)[0]
            shap.force_plot(
                self.explainer.expected_value[predicted_class],
                shap_values[predicted_class][0],
                X_single[0],
                feature_names=self.feature_names,
                matplotlib=True,
                show=False,
            )
        else:
            shap.force_plot(
                self.explainer.expected_value,
                shap_values[0],
                X_single[0],
                feature_names=self.feature_names,
                matplotlib=True,
                show=False,
            )

        save_path = save_path or os.path.join(PLOTS_DIR, "shap_force.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP force plot saved to {save_path}")

    def plot_dependence(self, X: np.ndarray, feature_idx: int = 0, save_path: str = None):
        """Generate SHAP dependence plot for a specific feature."""
        import shap

        shap_values = self.explain(X)

        plt.figure(figsize=(10, 6))
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        feature_name = self.feature_names[feature_idx] if self.feature_names else f"Feature {feature_idx}"
        shap.dependence_plot(
            feature_idx, shap_values, X,
            feature_names=self.feature_names,
            show=False,
        )
        plt.title(f"SHAP Dependence: {feature_name}", fontsize=14, fontweight="bold")

        save_path = save_path or os.path.join(PLOTS_DIR, f"shap_dependence_{feature_name}.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()


def generate_gradcam_grid(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    images: List[torch.Tensor],
    labels: List[int],
    save_path: str = None,
    device: torch.device = DEVICE,
):
    """Generate a grid of Grad-CAM visualizations for multiple samples."""
    gradcam = GradCAM(model, target_layer)
    n = len(images)
    fig, axes = plt.subplots(n, 3, figsize=(15, 5 * n))

    if n == 1:
        axes = axes.reshape(1, -1)

    for i, (img_tensor, label) in enumerate(zip(images, labels)):
        heatmap = gradcam.generate(img_tensor, device=device)

        # Denormalize for display
        img = img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        for c in range(3):
            img[:, :, c] = img[:, :, c] * PIXEL_STD[c] + PIXEL_MEAN[c]
        img = np.clip(img, 0, 1)

        heatmap_colored = cm.jet(heatmap)[:, :, :3]
        overlay = np.clip(0.6 * img + 0.4 * heatmap_colored, 0, 1)

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Original ({CLASS_NAMES[label]})", fontsize=11)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(heatmap, cmap="jet")
        axes[i, 1].set_title("Grad-CAM", fontsize=11)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Overlay", fontsize=11)
        axes[i, 2].axis("off")

    plt.suptitle("Grad-CAM Visualizations", fontsize=16, fontweight="bold")
    plt.tight_layout()

    save_path = save_path or os.path.join(PLOTS_DIR, "gradcam_grid.png")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Grad-CAM grid saved to {save_path}")
