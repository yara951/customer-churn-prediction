from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from src.config import (
    MODEL_PATH,
    CLASSIFICATION_THRESHOLD,
    ID_COLUMN,
)

from src.logger import get_logger


logger = get_logger(__name__)


def load_model(
    path: Path = MODEL_PATH,
) -> Pipeline:

    logger.info(f"Loading model from {path}")

    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {path}"
        )

    model = joblib.load(path)

    if not isinstance(model, Pipeline):
        raise TypeError(
            "Loaded model must be a sklearn Pipeline"
        )

    logger.info("Model loaded successfully")

    return model


def validate_input(
    df: pd.DataFrame,
    model: Pipeline,
) -> None:

    logger.info("Validating input data")

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame"
        )

    if df.empty:
        raise ValueError(
            "Input data cannot be empty"
        )

    if df.columns.duplicated().any():
        raise ValueError(
            "Duplicate columns are not allowed"
        )

    expected_features = set(
        model.feature_names_in_
    )

    received_features = set(
        df.columns
    )

    missing_features = (
        expected_features - received_features
    )

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

    logger.info(
        "Input validation completed successfully"
    )


def prepare_input(
    df: pd.DataFrame,
    model: Pipeline,
) -> pd.DataFrame:

    validate_input(df, model)

    logger.info("Preparing input data")

    expected_features = list(
        model.feature_names_in_
    )

    X = df.loc[:, expected_features].copy()

    if X.isna().any().any():

        missing_columns = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing values in columns: {missing_columns}"
        )

    logger.info(
        f"Input data prepared successfully: {X.shape}"
    )

    return X


def predict_probabilities(
    model: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:

    logger.info("Computing churn probabilities")

    classes = np.asarray(model.classes_)

    if not np.array_equal(classes, [0, 1]):
        raise ValueError(
            "Model classes must be [0, 1]"
        )

    probabilities = model.predict_proba(X)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Predicted probabilities contain invalid values"
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1"
        )

    logger.info(
        "Churn probabilities computed successfully"
    )

    return probabilities


def apply_threshold(
    probabilities: np.ndarray,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> np.ndarray:

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1"
        )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if probabilities.ndim != 1:
        raise ValueError(
            "Probabilities must be a one-dimensional array"
        )

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Probabilities must be finite and between 0 and 1"
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    logger.info(
        f"Classification threshold applied: {threshold}"
    )

    return predictions


def predict(
    df: pd.DataFrame,
    model: Pipeline,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> pd.DataFrame:

    logger.info("Starting prediction pipeline")

    X = prepare_input(df, model)

    probabilities = predict_probabilities(
        model,
        X,
    )

    predictions = apply_threshold(
        probabilities,
        threshold,
    )

    results = pd.DataFrame(index=df.index)

    if ID_COLUMN in df.columns:
        results[ID_COLUMN] = df[ID_COLUMN]

    results["churn_probability"] = probabilities

    results["churn_prediction"] = predictions

    logger.info(
        f"Prediction completed for {len(results)} customers"
    )

    return results