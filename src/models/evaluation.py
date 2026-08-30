import logging

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


logger = logging.getLogger(__name__)


def evaluate_classification_model(
    model,
    X_test,
    y_test,
) -> dict:

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    cm = confusion_matrix(y_test, y_pred)

    logger.info("Model evaluation completed.")

    logger.info(
        "ROC-AUC: %.4f",
        metrics["roc_auc"],
    )

    logger.info(
        "PR-AUC: %.4f",
        metrics["pr_auc"],
    )

    logger.info(
        "Precision: %.4f",
        metrics["precision"],
    )

    logger.info(
        "Recall: %.4f",
        metrics["recall"],
    )

    logger.info(
        "F1: %.4f",
        metrics["f1"],
    )

    logger.info(
        "Confusion Matrix:\n%s",
        cm,
    )

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
    }