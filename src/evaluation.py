import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.config import (
    CLASSIFICATION_THRESHOLD,
    COST_FN,
    COST_FP,
)
def evaluation_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv,
    scoring:dict,
) -> pd.DataFrame:

    results = cross_validate(
        estimator=pipeline,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        return_train_score=True
    )

    results_df = pd.DataFrame(results)

    summary = results_df.agg(["mean", "std"]).T

    return summary

def evaluate_threshold(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict:

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel().tolist()

    total_cost = (fn * COST_FN) + (fp * COST_FP)

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "total_cost": total_cost,
    }
    
def compute_binary_metrics(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:

    y_pred = model.predict(X)

    y_proba = model.predict_proba(X)[:, 1]
    return {
        "training_binary_precision": precision_score(
            y, y_pred, zero_division=0
        ),
        "training_binary_recall": recall_score(
            y, y_pred, zero_division=0
        ),
        "training_binary_f1": f1_score(
            y, y_pred, zero_division=0
        ),
        "training_average_precision": average_precision_score(
            y, y_proba
        ),
    }
    
    
def evaluate_model(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict:

    y_proba = model.predict_proba(X)[:, 1]

    roc_auc = roc_auc_score(y, y_proba)

    average_precision = average_precision_score(y, y_proba)
    default_threshold = 0.5

    y_pred_default = (y_proba >= default_threshold).astype(int)

    y_pred_optimized = (y_proba >= threshold).astype(int)

    default_metrics = evaluate_threshold(
        y,
        y_pred_default,
    )

    optimized_metrics = evaluate_threshold(
        y,
        y_pred_optimized,
    )
    
    default_cost = default_metrics["total_cost"]

    optimized_cost = optimized_metrics["total_cost"]

    cost_savings = default_cost - optimized_cost

    if default_cost > 0:
        savings_percentage = (cost_savings / default_cost) * 100
    else:
        savings_percentage = None
    metrics = {
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "default_threshold": default_threshold,
        "optimized_threshold": threshold,
        "default_cost": default_cost,
        "optimized_cost": optimized_cost,
        "cost_savings": cost_savings,
    }

    if savings_percentage is not None:
        metrics["savings_percentage"] = savings_percentage
    for key, value in default_metrics.items():
        if key != "total_cost":
            metrics[f"default_{key}"] = value

    for key, value in optimized_metrics.items():
        if key != "total_cost":
            metrics[f"optimized_{key}"] = value

    return metrics