import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    valid_missing = (
        df["TotalCharges"].isna()
        & (df["tenure"] == 0)
    )

    invalid_missing = (
        df["TotalCharges"].isna()
        & (df["tenure"] != 0)
    )

    if invalid_missing.any():
        raise ValueError(
            "Missing TotalCharges for customers with non-zero tenure."
        )

    df.loc[valid_missing, "TotalCharges"] = 0.0

    return df


NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

BINARY_FEATURES = [
    "SeniorCitizen"
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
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
    "PaymentMethod"
]

def build_preprocessor(scale: bool = True) -> ColumnTransformer:

    if scale:
        numerical_transformer = StandardScaler()
    else:
        numerical_transformer = "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer , NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ), CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor