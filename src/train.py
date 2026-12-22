import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    TRAIN_PATH,
    TEST_PATH,
    MODEL_PATH,
    TRACKING_URI,
    EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    SKOPS_TRUSTED_TYPES,
)

from src.data import (
    load_data,
    split_features_target,
)

from src.model import (
    build_model,
    load_hyperparameters,
)

from src.evaluation import (
    compute_binary_metrics,
    evaluate_model,
)

from src.logger import get_logger


logger = get_logger(__name__)


def configure_mlflow() -> None:

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    logger.info("MLflow configured successfully")
    
    
    
def load_datasets() -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
]:

    logger.info("Loading training and test datasets")

    df_train = load_data(TRAIN_PATH)

    df_test = load_data(TEST_PATH)

    X_train, y_train = split_features_target(df_train)

    X_test, y_test = split_features_target(df_test)

    logger.info(f"Training dataset shape: {X_train.shape}")

    logger.info(f"Test dataset shape: {X_test.shape}")

    return X_train, y_train, X_test, y_test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:

    logger.info("Building XGBoost pipeline")

    model = build_model()

    logger.info("Starting model training")

    model.fit(X_train, y_train)

    logger.info("Model training completed successfully")

    return model

def evaluate_trained_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, dict]:

    logger.info("Computing training metrics")

    training_metrics = compute_binary_metrics(
        model,
        X_train,
        y_train,
    )

    logger.info("Computing test metrics")

    test_metrics = evaluate_model(
        model,
        X_test,
        y_test,
    )

    logger.info(
        f"Test ROC AUC: {test_metrics['roc_auc']:.4f}"
    )

    logger.info(
        f"Optimized recall: {test_metrics['optimized_recall']:.4f}"
    )

    logger.info(
        f"Cost savings: {test_metrics['cost_savings']}"
    )

    return training_metrics, test_metrics

def log_mlflow_metrics(
    training_metrics: dict,
    test_metrics: dict,
) -> None:

    logger.info("Logging hyperparameters to MLflow")

    hyperparameters = load_hyperparameters()

    mlflow.log_params(hyperparameters)

    logger.info("Logging training metrics to MLflow")

    mlflow.log_metrics(training_metrics)

    logger.info("Logging test metrics to MLflow")

    mlflow.log_metrics({
        f"test_{key}": value
        for key, value in test_metrics.items()
    })

    logger.info("MLflow metrics logged successfully")
def save_model(model: Pipeline) -> None:

    logger.info("Saving trained model")

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
    )

    logger.info(
        f"Model saved successfully at {MODEL_PATH}"
    )
def register_model(
    model: Pipeline,
) -> None:

    logger.info("Registering model in MLflow")

    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        registered_model_name=REGISTERED_MODEL_NAME,
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )

    logger.info(
        "Model registered successfully in MLflow"
    )
    
def main() -> None:

    logger.info("Starting training pipeline")

    configure_mlflow()

    X_train, y_train, X_test, y_test = load_datasets()

    with mlflow.start_run(
        run_name="XGBoost Training Pipeline"
    ):

        model = train_model(
            X_train,
            y_train,
        )

        training_metrics, test_metrics = evaluate_trained_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
        )

        log_mlflow_metrics(
            training_metrics,
            test_metrics,
        )

        save_model(model)

        register_model(model)

    logger.info(
        "Training pipeline completed successfully"
    )


if __name__ == "__main__":
    main()