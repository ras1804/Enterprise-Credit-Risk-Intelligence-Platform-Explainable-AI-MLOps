import pandas as pd
import logging
import matplotlib.pyplot as plt

import src.utils.logger

from src.data.data_ingestion import DataIngestion
from src.utils.config import load_params
from src.data.data_validation import DataValidation
from src.features.feature_engineering import FeatureEngineering

from sklearn.model_selection import train_test_split

from src.models.logistic_regression import (
    build_logistic_regression_pipeline,
)

from src.models.xgboost_model import (
    build_xgboost_pipeline,
    optimize_xgboost,
)

from src.models.evaluation import (
    evaluate_classification_model,
)

from src.explainability.shap_explainer import (
    SHAPExplainer,
)

import mlflow
import mlflow.sklearn

from src.scorecard.scorecard import WOETransformer
from src.scorecard.scorecard import CreditScorecard
import shap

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
    # TRADITIONAL CREDIT SCORECARD
    # ==========================================================

    logger.info("Starting traditional credit scorecard analysis.")

    scorecard_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    woe_transformer = WOETransformer(
        n_bins=10,
        smoothing=0.5,
    )

    woe_transformer.fit(
        X_train[scorecard_features],
        y_train,
    )

    iv_table = woe_transformer.get_iv()

    logger.info("Credit scorecard Information Value:")
    logger.info("\n%s", iv_table)

    print("\n===== CREDIT SCORECARD INFORMATION VALUE =====")
    print(iv_table)

    scorecard = CreditScorecard(
        base_score=600,
        base_odds=50,
        pdo=20,
    )

    sample_probability = 0.20

    sample_score = scorecard.probability_to_score(
        sample_probability
    )

    sample_rating = scorecard.score_to_rating(
        sample_score
    )

    logger.info(
        "Example credit score: %.2f | Rating: %s",
        sample_score,
        sample_rating,
    )

    print("\n===== CREDIT SCORECARD =====")
    print(
        f"Example Default Probability: "
        f"{sample_probability:.2%}"
    )
    print(
        f"Credit Score: {sample_score:.2f}"
    )
    print(
        f"Risk Rating: {sample_rating}"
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
    # SHAP EXPLAINABILITY
    # ==========================================================

    logger.info(
        "Starting SHAP explainability analysis."
    )

    shap_explainer = SHAPExplainer(
        xgboost_model
    )

    # Fit SHAP explainer
    shap_explainer.fit(X_train)

    # ----------------------------------------------------------
    # GLOBAL EXPLANATION
    # ----------------------------------------------------------

    global_importance, shap_values = (
        shap_explainer.explain_global(X_test)
    )

    logger.info(
        "Top SHAP features:\n%s",
        global_importance.head(10).to_string(
            index=False
        ),
    )

    # Save global feature importance
    global_importance.to_csv(
        "global_shap_importance.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # CUSTOMER-LEVEL EXPLANATION
    # ----------------------------------------------------------

    customer = X_test.iloc[[0]]

    customer_explanation = (
        shap_explainer.explain_customer(
            customer
        )
    )

    logger.info(
        "Customer-level SHAP explanation generated."
    )

    customer_explanation.to_csv(
        "customer_shap_explanation.csv",
        index=False,
    )

    # ----------------------------------------------------------
    # SHAP SUMMARY PLOT
    # ----------------------------------------------------------

    plt.figure()

    shap.summary_plot(
        shap_values,
        shap_explainer._transform_data(X_test),
        feature_names=shap_explainer.feature_names,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        "shap_summary.png",
        bbox_inches="tight",
    )

    plt.close()

    logger.info(
        "SHAP summary plot saved successfully."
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