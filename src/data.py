from pathlib import Path

import pandas as pd

from src.config import ID_COLUMN, TARGET_COLUMN
from src.preprocessing import clean_data


def load_data(path: Path) -> pd.DataFrame:
    """Load and clean a customer churn dataset."""

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    df = clean_data(df)

    return df


def split_features_target(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and encode the target variable."""

    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])

    y = df[TARGET_COLUMN].map({
        "No": 0,
        "Yes": 1
    })

    if y.isna().any():
        raise ValueError("Invalid or missing target values.")

    return X, y