import json
from pathlib import Path

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import HYPERPARAMETERS_PATH, RANDOM_STATE, N_JOBS
from src.preprocessing import build_preprocessor

def load_hyperparameters(
    path: Path = HYPERPARAMETERS_PATH
) -> dict:
    """Load optimized XGBoost hyperparameters."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Hyperparameters file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        hyperparameters = json.load(file)

    if "xgboost" not in hyperparameters:
        raise KeyError("XGBoost hyperparameters not found.")

    return hyperparameters["xgboost"]


def build_model() -> Pipeline:
    """Build the optimized XGBoost pipeline."""

    hyperparameters = load_hyperparameters()

    preprocessor = build_preprocessor(scale=False)

    model = XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=N_JOBS
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor",preprocessor),
            ("model", model)
        ]
    )

    pipeline.set_params(**hyperparameters)

    return pipeline


