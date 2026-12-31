"""Exact training preprocessing, validation, and feature engineering pipeline."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["New", "Medium", "Long", "Very Long"]

INTERNET_SERVICES = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

RAW_FEATURE_COLUMNS = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)


@dataclass(frozen=True)
class PreprocessingArtifacts:
    """Loaded fitted preprocessing objects and verified column schema."""

    encoder: Any
    scaler: Any
    categorical_columns: list[str]
    numerical_columns: list[str]
    service_columns: list[str]
    expected_feature_count: int
    allowed_categories: dict[str, list[str]]


def _load_artifact(path: Path) -> Any:
    """Load a joblib artifact with deduplicated warnings and clear errors."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact file: {path}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(path)
    for msg in dict.fromkeys(str(w.message) for w in caught):
        logger.warning("While loading %s: %s", path.name, msg)
    return obj


def load_preprocessing_artifacts(
    models_dir: Path = MODELS_DIR,
) -> PreprocessingArtifacts:
    """Load and validate saved encoder, scaler, and training column definitions."""
    encoder = _load_artifact(models_dir / "onehot_encoder.pkl")
    scaler = _load_artifact(models_dir / "standard_scaler.pkl")
    categorical_columns = list(_load_artifact(models_dir / "categorical_columns.pkl"))
    numerical_columns = list(_load_artifact(models_dir / "numerical_columns.pkl"))
    service_columns = list(_load_artifact(models_dir / "service_columns.pkl"))

    if list(getattr(encoder, "feature_names_in_", [])) != categorical_columns:
        raise ValueError("OneHotEncoder feature_names_in_ does not match categorical_columns.pkl.")
    if list(getattr(scaler, "feature_names_in_", [])) != numerical_columns:
        raise ValueError("StandardScaler feature_names_in_ does not match numerical_columns.pkl.")

    allowed_categories = {
        col: [str(cat) for cat in cats]
        for col, cats in zip(categorical_columns, encoder.categories_)
    }
    expected_features = len(encoder.get_feature_names_out()) + int(scaler.n_features_in_)

    return PreprocessingArtifacts(
        encoder=encoder,
        scaler=scaler,
        categorical_columns=categorical_columns,
        numerical_columns=numerical_columns,
        service_columns=service_columns,
        expected_feature_count=expected_features,
        allowed_categories=allowed_categories,
    )


def _parse_number(val: Any) -> float | None:
    """Parse a finite numeric scalar without inventing missing values."""
    if pd.isna(val) or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def _validate_row(row: dict[str, Any], artifacts: PreprocessingArtifacts) -> list[str]:
    """Validate one raw customer record against dataset schema and service dependencies."""
    errors: list[str] = []

    sc = _parse_number(row.get("SeniorCitizen"))
    if sc is None or float(int(sc)) != sc or int(sc) not in (0, 1):
        errors.append("SeniorCitizen must be 0 or 1")

    tenure = _parse_number(row.get("tenure"))
    if tenure is None or float(int(tenure)) != tenure or not (0 <= int(tenure) <= 72):
        errors.append("tenure must be an integer between 0 and 72")

    monthly = _parse_number(row.get("MonthlyCharges"))
    if monthly is None or monthly < 0:
        errors.append("MonthlyCharges must be a non-negative number")

    total = _parse_number(row.get("TotalCharges"))
    if total is None or total < 0:
        errors.append("TotalCharges is missing or not a non-negative number")

    for col in artifacts.categorical_columns:
        if col == "TenureGroup":
            continue
        val = row.get(col)
        allowed = artifacts.allowed_categories[col]
        if pd.isna(val) or not isinstance(val, str) or val not in allowed:
            errors.append(f"{col}={val!r} is invalid")

    if row.get("PhoneService") == "No" and row.get("MultipleLines") != "No phone service":
        errors.append("MultipleLines must be 'No phone service' when PhoneService is 'No'")
    elif row.get("PhoneService") == "Yes" and row.get("MultipleLines") not in ("No", "Yes"):
        errors.append("MultipleLines must be 'Yes' or 'No' when PhoneService is 'Yes'")

    inet = row.get("InternetService")
    if inet == "No":
        if any(row.get(svc) != "No internet service" for svc in INTERNET_SERVICES):
            errors.append("Internet add-ons must be 'No internet service' when InternetService is 'No'")
    elif inet in ("DSL", "Fiber optic"):
        if any(row.get(svc) not in ("No", "Yes") for svc in INTERNET_SERVICES):
            errors.append("Internet add-ons must be 'Yes' or 'No' when InternetService is active")

    return errors


def validate_single_input(record: dict[str, Any], artifacts: PreprocessingArtifacts) -> list[str]:
    """Validate a single customer record prior to preprocessing."""
    return _validate_row(record, artifacts)


def validate_batch_dataframe(
    df: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Validate batch CSV rows without mutating or imputing missing values."""
    missing_cols = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        return missing_cols, pd.DataFrame(), pd.DataFrame()

    valid_idx: list[Any] = []
    invalid_rows: list[dict[str, Any]] = []
    has_id = "customerID" in df.columns

    for row_num, (orig_idx, record) in enumerate(zip(df.index, df.to_dict(orient="records")), start=1):
        row_errors = _validate_row(record, artifacts)
        if row_errors:
            entry: dict[str, Any] = {"Row_Number": row_num}
            if has_id:
                entry["customerID"] = record.get("customerID")
            entry["Errors"] = "; ".join(row_errors)
            invalid_rows.append(entry)
        else:
            valid_idx.append(orig_idx)

    return [], df.loc[valid_idx].copy().reset_index(drop=True), pd.DataFrame(invalid_rows)


def preprocess_features(
    df: pd.DataFrame,
    artifacts: PreprocessingArtifacts,
) -> np.ndarray:
    """Apply exact training feature engineering, OneHotEncoder, and StandardScaler."""
    work = df.copy()
    work["SeniorCitizen"] = pd.to_numeric(work["SeniorCitizen"], errors="raise").astype(int)
    work["tenure"] = pd.to_numeric(work["tenure"], errors="raise").astype(int)
    work["MonthlyCharges"] = pd.to_numeric(work["MonthlyCharges"], errors="raise").astype(float)
    work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="raise").astype(float)

    binned_tenure = pd.cut(work["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    if binned_tenure.isna().any():
        raise ValueError("Tenure values fell outside supported bins [0, 72].")
    work["TenureGroup"] = binned_tenure.astype(str)
    work["TotalServices"] = (work[artifacts.service_columns] == "Yes").sum(axis=1).astype(int)

    X_cat = artifacts.encoder.transform(work[artifacts.categorical_columns])
    X_num = artifacts.scaler.transform(work[artifacts.numerical_columns])

    X_cat_dense = X_cat.toarray() if sparse.issparse(X_cat) else np.asarray(X_cat, dtype=np.float64)
    X_processed = np.hstack([X_cat_dense, np.asarray(X_num, dtype=np.float64)])

    if X_processed.shape[1] != artifacts.expected_feature_count:
        raise RuntimeError(
            f"Feature count mismatch: got {X_processed.shape[1]}, expected {artifacts.expected_feature_count}."
        )
    return X_processed
