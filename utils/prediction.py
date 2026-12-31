"""Trained model registry, loading, and churn inference utilities."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from utils.preprocessing import MODELS_DIR

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and held-out test metrics for a trained churn classifier."""

    key: str
    display_name: str
    filename: str
    accuracy_pct: float
    precision: float
    recall: float
    f1: float


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "stacking": ModelSpec(
        key="stacking",
        display_name="Tuned Stacking Classifier",
        filename="tuned_stacking_model.pkl",
        accuracy_pct=77.57,
        precision=0.56,
        recall=0.73,
        f1=0.63,
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        display_name="Tuned Random Forest",
        filename="tuned_random_forest_model.pkl",
        accuracy_pct=77.00,
        precision=0.55,
        recall=0.76,
        f1=0.64,
    ),
}

DEFAULT_MODEL_KEY = "stacking"


@dataclass(frozen=True)
class PredictionResult:
    """Model inference result across one or more customer rows."""

    labels: list[str]
    probabilities: np.ndarray | None
    supports_probability: bool


def load_trained_model(
    model_key: str,
    models_dir: Path = MODELS_DIR,
    expected_n_features: int | None = None,
) -> Any:
    """Load a trained .pkl classifier and verify compatibility."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key '{model_key}'.")

    model_path = models_dir / MODEL_REGISTRY[model_key].filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model file not found: {model_path}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = joblib.load(model_path)
    for msg in dict.fromkeys(str(w.message) for w in caught):
        logger.warning("While loading %s: %s", model_path.name, msg)

    n_features = getattr(model, "n_features_in_", None)
    if expected_n_features is not None and n_features is not None and int(n_features) != expected_n_features:
        raise ValueError(
            f"Model expects {n_features} features, but preprocessing produced {expected_n_features}."
        )
    return model


def predict_churn(model: Any, X_processed: np.ndarray) -> PredictionResult:
    """Generate Churn / No Churn predictions and probabilities when supported."""
    raw_preds = np.asarray(model.predict(X_processed))
    labels = ["Churn" if (p == 1 or str(p).lower() == "yes") else "No Churn" for p in raw_preds]

    probabilities: np.ndarray | None = None
    supports_proba = hasattr(model, "predict_proba") and callable(model.predict_proba)
    if supports_proba:
        proba_matrix = np.asarray(model.predict_proba(X_processed), dtype=float)
        classes = list(getattr(model, "classes_", []))
        pos_idx = classes.index(1) if 1 in classes else (classes.index("Yes") if "Yes" in classes else 1)
        if proba_matrix.ndim == 2 and proba_matrix.shape[1] > pos_idx:
            probabilities = np.clip(proba_matrix[:, pos_idx], 0.0, 1.0)
        else:
            supports_proba = False

    return PredictionResult(
        labels=labels,
        probabilities=probabilities,
        supports_probability=supports_proba,
    )
