import pandas as pd
import logging
import src.utils.logger
from src.data.data_ingestion import DataIngestion
from src.utils.config import load_params
from src.data.data_validation import DataValidation
from src.features.feature_engineering import FeatureEngineering
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src.models.logistic_regression import (
    build_logistic_regression_pipeline,
)

logger = logging.getLogger(__name__)

def main():

    params = load_params()

    ingestion = DataIngestion(params)
    df = ingestion.run()

    validator = DataValidation(df, params)
    df = validator.run()

    feature_engineering = FeatureEngineering(params)

    df = feature_engineering.remove_duplicates(df)

    df = feature_engineering.remove_invalid_records(df)

    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["training"]["test_size"],
        random_state=params["training"]["random_state"],
        stratify=y,
    )

    model = build_logistic_regression_pipeline(params)

    logger.info("Training Logistic Regression model.")

    model.fit(X_train, y_train)

    logger.info("Logistic Regression training completed.")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]


    roc_auc = roc_auc_score(y_test, y_proba)

    pr_auc = average_precision_score(
        y_test,
        y_proba,
    )

    precision = precision_score(
        y_test,
        y_pred,
    )

    recall = recall_score(
        y_test,
        y_pred,
    )

    f1 = f1_score(
        y_test,
        y_pred,
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
    )


    logger.info("Logistic Regression evaluation:")
    logger.info("ROC-AUC: %.4f", roc_auc)
    logger.info("PR-AUC: %.4f", pr_auc)
    logger.info("Precision: %.4f", precision)
    logger.info("Recall: %.4f", recall)
    logger.info("F1: %.4f", f1)

    logger.info("Confusion Matrix:\n%s", cm)


    print("\n===== Logistic Regression Evaluation =====")

    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1       : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    # X_train = feature_engineering.fit_transform(X_train)

    # X_test = feature_engineering.transform(X_test)

    # print("\nTraining shape:", X_train.shape)
    # print("Testing shape:", X_test.shape)
    # print(
    # feature_engineering.preprocessor
    # .get_feature_names_out()
    # )

    # print("\nFeature names:")
    # print(X_train.columns.tolist())

    # print("\nTraining missing values:")
    # print(X_train.isnull().sum().sum())

    # print("\nTesting missing values:")
    # print(X_test.isnull().sum().sum())

    # print("\nTraining data types:")
    # print(X_train.dtypes.value_counts())

    # print("\nTarget distribution:")
    # print(y.value_counts())

    # print("\nTarget percentage:")
    # print(y.value_counts(normalize=True) * 100)

    # print("\nTraining target distribution:")
    # print(y_train.value_counts(normalize=True))

    # print("\nTesting target distribution:")
    # print(y_test.value_counts(normalize=True))

if __name__ == "__main__":
    main()