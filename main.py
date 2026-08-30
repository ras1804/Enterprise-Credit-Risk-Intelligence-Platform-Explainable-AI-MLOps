import logging

import mlflow
import mlflow.sklearn
import pandas as pd

import src.utils.logger

from sklearn.model_selection import train_test_split

from src.data.data_ingestion import DataIngestion
from src.data.data_validation import DataValidation
from src.features.feature_engineering import FeatureEngineering
from src.models.evaluation import evaluate_classification_model
from src.models.logistic_regression import (
    build_logistic_regression_pipeline,
)
from src.models.xgboost_model import (
    build_xgboost_pipeline,
    optimize_xgboost,
)
from src.utils.config import load_params


logger = logging.getLogger(__name__)


def main():

    # ==========================================================
    # 1. LOAD CONFIGURATION
    # ==========================================================

    params = load_params()

    logger.info("Starting Credit Risk ML pipeline.")


    # ==========================================================
    # 2. DATA INGESTION
    # ==========================================================

    ingestion = DataIngestion(params)

    df = ingestion.run()


    # ==========================================================
    # 3. DATA VALIDATION
    # ==========================================================

    validator = DataValidation(
        df,
        params,
    )

    df = validator.run()


    # ==========================================================
    # 4. DATA CLEANING / FEATURE ENGINEERING
    # ==========================================================

    feature_engineering = FeatureEngineering(params)

    df = feature_engineering.remove_duplicates(df)

    df = feature_engineering.remove_invalid_records(df)


    # ==========================================================
    # 5. SEPARATE FEATURES AND TARGET
    # ==========================================================

    X = df.drop(columns=["loan_status"])

    y = df["loan_status"]


    # ==========================================================
    # 6. TRAIN / TEST SPLIT
    # ==========================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["training"]["test_size"],
        random_state=params["training"]["random_state"],
        stratify=y,
    )

    logger.info(
        "Train/Test split completed. Train: %s | Test: %s",
        X_train.shape,
        X_test.shape,
    )


    # ==========================================================
    # 7. MLFLOW EXPERIMENT
    # ==========================================================

    mlflow.set_experiment(
        "credit-risk-model-comparison"
    )


    # ==========================================================
    # 8. LOGISTIC REGRESSION
    # ==========================================================

    with mlflow.start_run(
        run_name="logistic-regression"
    ):

        logger.info(
            "Starting Logistic Regression training."
        )

        logistic_model = build_logistic_regression_pipeline(
            params
        )

        logistic_model.fit(
            X_train,
            y_train,
        )

        logger.info(
            "Logistic Regression training completed."
        )

        logistic_results = evaluate_classification_model(
            logistic_model,
            X_test,
            y_test,
        )


        # ------------------------------------------------------
        # Log parameters
        # ------------------------------------------------------

        mlflow.log_params({
            "model": "LogisticRegression",
            "test_size": params["training"]["test_size"],
            "random_state": params["training"]["random_state"],
            "max_iter": 1000,
        })


        # ------------------------------------------------------
        # Log metrics
        # ------------------------------------------------------

        mlflow.log_metrics(
            logistic_results["metrics"]
        )


        # ------------------------------------------------------
        # Log model
        # ------------------------------------------------------

        mlflow.sklearn.log_model(
            logistic_model,
            name="logistic_regression",
            input_example=X_test.head(5),
            serialization_format="cloudpickle",
        )

        logger.info(
            "Logistic Regression model logged to MLflow."
        )


    # ==========================================================
    # 9. XGBOOST
    # ==========================================================

    with mlflow.start_run(
        run_name="xgboost-optimized"
    ):

        logger.info(
            "Starting XGBoost training."
        )

        xgboost_pipeline = build_xgboost_pipeline(
            params
        )


        # ------------------------------------------------------
        # Hyperparameter optimization
        # ------------------------------------------------------

        xgboost_search = optimize_xgboost(
            xgboost_pipeline,
            X_train,
            y_train,
            params,
        )


        # ------------------------------------------------------
        # Select best estimator
        # ------------------------------------------------------

        xgboost_model = (
            xgboost_search.best_estimator_
        )

        logger.info(
            "Best XGBoost model selected."
        )


        # ------------------------------------------------------
        # Evaluate model
        # ------------------------------------------------------

        xgboost_results = evaluate_classification_model(
            xgboost_model,
            X_test,
            y_test,
        )


        # ------------------------------------------------------
        # Log general parameters
        # ------------------------------------------------------

        mlflow.log_params({
            "model": "XGBoost",
            "test_size": params["training"]["test_size"],
            "random_state": params["training"]["random_state"],
            "search_iterations": params["xgboost"]["search"]["n_iter"],
            "cv_folds": params["xgboost"]["search"]["cv"],
        })


        # ------------------------------------------------------
        # Log best hyperparameters
        # ------------------------------------------------------

        best_params = {
            key.replace(
                "model__",
                ""
            ): value
            for key, value in xgboost_search.best_params_.items()
        }

        mlflow.log_params(best_params)


        # ------------------------------------------------------
        # Log cross-validation score
        # ------------------------------------------------------

        mlflow.log_metric(
            "best_cv_roc_auc",
            xgboost_search.best_score_,
        )


        # ------------------------------------------------------
        # Log test metrics
        # ------------------------------------------------------

        mlflow.log_metrics(
            xgboost_results["metrics"]
        )


        # ------------------------------------------------------
        # Log model
        # ------------------------------------------------------

        mlflow.sklearn.log_model(
            xgboost_model,
            name="xgboost",
            input_example=X_test.head(5),
            serialization_format="cloudpickle",
        )

        logger.info(
            "XGBoost model logged to MLflow."
        )


    # ==========================================================
    # 10. MODEL COMPARISON
    # ==========================================================

    logger.info(
        "Model comparison:"
    )

    logger.info(
        "Logistic Regression ROC-AUC: %.4f",
        logistic_results["metrics"]["roc_auc"],
    )

    logger.info(
        "XGBoost ROC-AUC: %.4f",
        xgboost_results["metrics"]["roc_auc"],
    )


    if (
        xgboost_results["metrics"]["roc_auc"]
        >
        logistic_results["metrics"]["roc_auc"]
    ):
        best_model_name = "XGBoost"
    else:
        best_model_name = "Logistic Regression"


    logger.info(
        "Selected best model: %s",
        best_model_name,
    )


    # ==========================================================
    # 11. FINAL OUTPUT
    # ==========================================================

    print("\n===== MODEL COMPARISON =====")

    print(
        f"Logistic Regression ROC-AUC: "
        f"{logistic_results['metrics']['roc_auc']:.4f}"
    )

    print(
        f"XGBoost ROC-AUC: "
        f"{xgboost_results['metrics']['roc_auc']:.4f}"
    )

    print(
        f"\nBest Model: {best_model_name}"
    )


    logger.info(
        "Credit Risk ML pipeline completed successfully."
    )


if __name__ == "__main__":
    main()