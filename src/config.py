from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Data paths
RAW_DATA_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"
TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"
SKOPS_TRUSTED_TYPES = [
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]
# Model paths
MODEL_PATH = MODELS_DIR / "xgboost_pipeline.joblib"
MODEL_CONFIG_PATH = MODELS_DIR / "model_config.json"
HYPERPARAMETERS_PATH = REPORTS_DIR / "best_hyperparameters.json"
LOGS_DIR = PROJECT_ROOT / "logs"

LOG_FILE_PATH = LOGS_DIR / "customer_churn.log"
# Data configuration
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
N_JOBS = 1
TEST_SIZE = 0.2
N_SPLITS = 5

# Business configuration
CLASSIFICATION_THRESHOLD = 0.08
COST_FN = 500
COST_FP = 50

# MLflow configuration
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Customer Churn Prediction"
REGISTERED_MODEL_NAME = "CustomerChurnXGBoost"