"""
Traditional Machine Learning Models for Alzheimer's Disease Detection.
Includes SVM, Random Forest, and XGBoost classifiers.
"""

import numpy as np
import joblib
import os
from typing import Dict, Tuple, Optional, Any
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score
)
import xgboost as xgb
import logging

from src.config import (
    NUM_CLASSES, CLASS_NAMES,
    SVM_CONFIG, RF_CONFIG, XGBOOST_CONFIG,
    MODELS_DIR, RANDOM_SEED
)

logger = logging.getLogger(__name__)


class BaseMLModel:
    """Base class for traditional ML models."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        results = {
            "accuracy": accuracy_score(y, y_pred),
            "f1_score": f1_score(y, y_pred, average="weighted"),
            "classification_report": classification_report(
                y, y_pred, target_names=CLASS_NAMES, output_dict=True
            ),
            "confusion_matrix": confusion_matrix(y, y_pred),
            "predictions": y_pred,
            "probabilities": y_proba,
        }
        try:
            if NUM_CLASSES == 2:
                results["auc_roc"] = roc_auc_score(y, y_proba[:, 1])
            else:
                results["auc_roc"] = roc_auc_score(y, y_proba, multi_class="ovr", average="macro")
        except ValueError as e:
            logger.warning(f"Could not compute AUC-ROC: {e}")
            results["auc_roc"] = None
        return results

    def save(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, f"{self.model_name}.joblib")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"model": self.model, "scaler": self.scaler, "model_name": self.model_name}, path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.model_name = data["model_name"]
        self.is_fitted = True


class SVMClassifier(BaseMLModel):
    """SVM classifier with RBF kernel for MRI feature classification."""

    def __init__(self, config: dict = None):
        super().__init__("svm_classifier")
        self.config = config or SVM_CONFIG

    def fit(self, X: np.ndarray, y: np.ndarray, grid_search: bool = False) -> Dict[str, float]:
        X_scaled = self.scaler.fit_transform(X)
        if grid_search:
            param_grid = {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", "auto", 0.01, 0.001], "kernel": ["rbf", "poly"]}
            grid = GridSearchCV(SVC(probability=True, random_state=RANDOM_SEED), param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
            grid.fit(X_scaled, y)
            self.model = grid.best_estimator_
            logger.info(f"Best SVM params: {grid.best_params_}, CV acc: {grid.best_score_:.4f}")
        else:
            self.model = SVC(kernel=self.config["kernel"], C=self.config["C"], gamma=self.config["gamma"],
                           probability=self.config["probability"], random_state=RANDOM_SEED, class_weight="balanced")
            self.model.fit(X_scaled, y)
        self.is_fitted = True
        train_acc = accuracy_score(y, self.model.predict(X_scaled))
        logger.info(f"SVM Training Accuracy: {train_acc:.4f}")
        return {"train_accuracy": train_acc}


class RandomForestModel(BaseMLModel):
    """Random Forest classifier for Alzheimer's detection."""

    def __init__(self, config: dict = None):
        super().__init__("random_forest")
        self.config = config or RF_CONFIG

    def fit(self, X: np.ndarray, y: np.ndarray, grid_search: bool = False) -> Dict[str, float]:
        X_scaled = self.scaler.fit_transform(X)
        if grid_search:
            param_grid = {"n_estimators": [100, 300, 500], "max_depth": [10, 20, 30, None], "min_samples_split": [2, 5, 10]}
            grid = GridSearchCV(RandomForestClassifier(random_state=RANDOM_SEED, class_weight="balanced", n_jobs=-1),
                              param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
            grid.fit(X_scaled, y)
            self.model = grid.best_estimator_
            logger.info(f"Best RF params: {grid.best_params_}, CV acc: {grid.best_score_:.4f}")
        else:
            self.model = RandomForestClassifier(
                n_estimators=self.config["n_estimators"], max_depth=self.config["max_depth"],
                min_samples_split=self.config["min_samples_split"], min_samples_leaf=self.config["min_samples_leaf"],
                max_features=self.config["max_features"], class_weight=self.config["class_weight"],
                n_jobs=self.config["n_jobs"], random_state=RANDOM_SEED)
            self.model.fit(X_scaled, y)
        self.is_fitted = True
        train_acc = accuracy_score(y, self.model.predict(X_scaled))
        logger.info(f"Random Forest Training Accuracy: {train_acc:.4f}")
        return {"train_accuracy": train_acc}

    def get_feature_importance(self) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")
        return self.model.feature_importances_


class XGBoostModel(BaseMLModel):
    """XGBoost classifier with gradient boosting."""

    def __init__(self, config: dict = None):
        super().__init__("xgboost")
        self.config = config or XGBOOST_CONFIG

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None,
            grid_search: bool = False) -> Dict[str, float]:
        X_scaled = self.scaler.fit_transform(X)
        class_counts = np.bincount(y)
        class_weights = len(y) / (len(class_counts) * class_counts)
        sample_weights = np.array([class_weights[label] for label in y])

        if grid_search:
            param_grid = {"n_estimators": [100, 300, 500], "max_depth": [4, 6, 8], "learning_rate": [0.01, 0.05, 0.1]}
            grid = GridSearchCV(xgb.XGBClassifier(eval_metric="mlogloss", random_state=RANDOM_SEED),
                              param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
            grid.fit(X_scaled, y, sample_weight=sample_weights)
            self.model = grid.best_estimator_
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=self.config["n_estimators"], max_depth=self.config["max_depth"],
                learning_rate=self.config["learning_rate"], subsample=self.config["subsample"],
                colsample_bytree=self.config["colsample_bytree"], reg_alpha=self.config["reg_alpha"],
                reg_lambda=self.config["reg_lambda"], eval_metric=self.config["eval_metric"],
                random_state=RANDOM_SEED, n_jobs=-1)
            fit_params = {"sample_weight": sample_weights}
            if X_val is not None and y_val is not None:
                X_val_scaled = self.scaler.transform(X_val)
                fit_params["eval_set"] = [(X_val_scaled, y_val)]
                fit_params["verbose"] = False
            self.model.fit(X_scaled, y, **fit_params)
        self.is_fitted = True
        train_acc = accuracy_score(y, self.model.predict(X_scaled))
        logger.info(f"XGBoost Training Accuracy: {train_acc:.4f}")
        return {"train_accuracy": train_acc}

    def get_feature_importance(self) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")
        return self.model.feature_importances_


def compare_ml_models(X_train, y_train, X_test, y_test) -> Dict[str, Dict]:
    """Train and compare all traditional ML models."""
    models = {"SVM": SVMClassifier(), "Random Forest": RandomForestModel(), "XGBoost": XGBoostModel()}
    results = {}
    for name, model in models.items():
        logger.info(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        eval_results = model.evaluate(X_test, y_test)
        results[name] = eval_results
        logger.info(f"{name} - Accuracy: {eval_results['accuracy']:.4f}, F1: {eval_results['f1_score']:.4f}")
    return results
