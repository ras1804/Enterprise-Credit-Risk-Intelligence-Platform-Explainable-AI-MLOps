import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import shap
from mlflow.tracking import MlflowClient
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

import src.utils.logger  # noqa: F401  (configures logging)

from src.data.data_ingestion import DataIngestion
from src.data.data_validation import DataValidation
from src.explainability.shap_explainer import SHAPExplainer
from src.features.feature_engineering import FeatureEngineering
from src.models.evaluation import evaluate_classification_model
from src.models.logistic_regression import build_logistic_regression_pipeline
from src.models.xgboost_model import build_xgboost_pipeline, optimize_xgboost
from src.scorecard.scorecard import CreditScorecard, WOETransformer
from src.utils.config import configure_mlflow, load_params


logger = logging.getLogger(__name__)

TARGET = "loan_status"
SHAP_BACKGROUND_ARTIFACT = "shap/background_sample.csv"
REPORTS_DIR = Path("reports")


def log_shap_background(X_train, params):
    """
    Store a sample of raw training rows with the run so the app
    can build a LinearExplainer without access to the dataset.
    """

    size = min(params["training"]["shap_background_size"], len(X_train))

    background = X_train.sample(
        n=size,
        random_state=params["training"]["random_state"],
    )

    mlflow.log_text(
        background.to_csv(index=False),
        SHAP_BACKGROUND_ARTIFACT,
    )


def register_champion(model_info, params) -> str:
    """
    Register the selected model and point the champion alias at it.
    The Streamlit app always serves the champion.
    """

    registry_config = params["mlflow"]

    model_version = mlflow.register_model(
        model_info.model_uri,
        registry_config["registered_model_name"],
    )

    MlflowClient().set_registered_model_alias(
        registry_config["registered_model_name"],
        registry_config["champion_alias"],
        model_version.version,
    )

    return model_version.version


def main():

    # ==========================================================
    # 1. LOAD CONFIGURATION
    # ==========================================================

    params = load_params()

    tracking_uri = configure_mlflow(params)

    logger.info(
        "Starting Credit Risk ML pipeline (MLflow: %s).",
        tracking_uri,
    )

    REPORTS_DIR.mkdir(exist_ok=True)

    # ==========================================================
    # 2. DATA INGESTION
    # ==========================================================

    df = DataIngestion(params).run()

    # ==========================================================
    # 3. DATA VALIDATION
    # ==========================================================

    df = DataValidation(df, params).run()

    # ==========================================================
    # 4. DATA CLEANING (rule based, no statistics learned)
    # ==========================================================

    cleaner = FeatureEngineering(params)

    df = cleaner.remove_duplicates(df)
    df = cleaner.remove_invalid_records(df)

    # ==========================================================
    # 5. SEPARATE FEATURES AND TARGET
    # ==========================================================

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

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

    cv = StratifiedKFold(
        n_splits=params["training"]["cv_folds"],
        shuffle=True,
        random_state=params["training"]["random_state"],
    )

    selection_metric = params["training"]["selection_metric"]

    # ==========================================================
    # 7. TRADITIONAL CREDIT SCORECARD (Information Value)
    # ==========================================================

    logger.info("Starting traditional credit scorecard analysis.")

    scorecard_config = params["scorecard"]

    woe_transformer = WOETransformer(
        n_bins=scorecard_config["woe_bins"],
        smoothing=scorecard_config["woe_smoothing"],
    )

    # Numeric and categorical features are both binned.
    woe_transformer.fit(X_train, y_train)

    iv_table = woe_transformer.get_iv()

    logger.info("Credit scorecard Information Value:\n%s", iv_table)

    iv_table.to_csv(
        REPORTS_DIR / "information_value.csv",
        index_label="feature",
    )

    print("\n===== CREDIT SCORECARD INFORMATION VALUE =====")
    print(iv_table)

    scorecard = CreditScorecard.from_params(params)

    print("\n===== CREDIT SCORECARD RATING CUT-OFFS =====")
    for min_score, rating in scorecard.rating_thresholds():
        print(f"{rating:<15} score >= {min_score:.1f}")

    # ==========================================================
    # 8. MLFLOW EXPERIMENT
    # ==========================================================

    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    candidates = {}

    # ==========================================================
    # 9. LOGISTIC REGRESSION
    # ==========================================================

    with mlflow.start_run(run_name="logistic-regression") as run:

        logger.info("Starting Logistic Regression training.")

        logistic_model = build_logistic_regression_pipeline(params)

        # Model selection score, computed on training data only.
        logistic_cv_score = cross_val_score(
            logistic_model,
            X_train,
            y_train,
            cv=cv,
            scoring=selection_metric,
            n_jobs=-1,
        ).mean()

        logistic_model.fit(X_train, y_train)

        logger.info(
            "Logistic Regression training completed. CV %s: %.4f",
            selection_metric,
            logistic_cv_score,
        )

        logistic_results = evaluate_classification_model(
            logistic_model,
            X_test,
            y_test,
        )

        mlflow.log_params({
            "model": "LogisticRegression",
            "test_size": params["training"]["test_size"],
            "random_state": params["training"]["random_state"],
            "cv_folds": params["training"]["cv_folds"],
            "max_iter": logistic_model.named_steps["model"].max_iter,
        })

        mlflow.log_metric(f"cv_{selection_metric}", logistic_cv_score)

        mlflow.log_metrics(
            {f"test_{k}": v for k, v in logistic_results["metrics"].items()}
        )

        log_shap_background(X_train, params)

        logistic_info = mlflow.sklearn.log_model(
            logistic_model,
            name="logistic_regression",
            input_example=X_test.head(5),
            serialization_format="cloudpickle",
        )

        candidates["Logistic Regression"] = {
            "model": logistic_model,
            "model_info": logistic_info,
            "run_id": run.info.run_id,
            "cv_score": logistic_cv_score,
            "test_metrics": logistic_results["metrics"],
        }

        logger.info("Logistic Regression model logged to MLflow.")

    # ==========================================================
    # 10. XGBOOST
    # ==========================================================

    with mlflow.start_run(run_name="xgboost-optimized") as run:

        logger.info("Starting XGBoost training.")

        xgboost_search = optimize_xgboost(
            build_xgboost_pipeline(params),
            X_train,
            y_train,
            params,
        )

        xgboost_model = xgboost_search.best_estimator_

        logger.info("Best XGBoost model selected.")

        xgboost_results = evaluate_classification_model(
            xgboost_model,
            X_test,
            y_test,
        )

        mlflow.log_params({
            "model": "XGBoost",
            "test_size": params["training"]["test_size"],
            "random_state": params["training"]["random_state"],
            "search_iterations": params["xgboost"]["search"]["n_iter"],
            "cv_folds": params["xgboost"]["search"]["cv"],
        })

        mlflow.log_params({
            key.replace("model__", ""): value
            for key, value in xgboost_search.best_params_.items()
        })

        mlflow.log_metric(
            f"cv_{selection_metric}",
            xgboost_search.best_score_,
        )

        mlflow.log_metrics(
            {f"test_{k}": v for k, v in xgboost_results["metrics"].items()}
        )

        log_shap_background(X_train, params)

        xgboost_info = mlflow.sklearn.log_model(
            xgboost_model,
            name="xgboost",
            input_example=X_test.head(5),
            serialization_format="cloudpickle",
        )

        candidates["XGBoost"] = {
            "model": xgboost_model,
            "model_info": xgboost_info,
            "run_id": run.info.run_id,
            "cv_score": xgboost_search.best_score_,
            "test_metrics": xgboost_results["metrics"],
        }

        logger.info("XGBoost model logged to MLflow.")

    # ==========================================================
    # 11. MODEL SELECTION (cross-validation score, not test set)
    # ==========================================================

    best_model_name = max(
        candidates,
        key=lambda name: candidates[name]["cv_score"],
    )

    best = candidates[best_model_name]

    for name, candidate in candidates.items():
        logger.info(
            "%s | CV %s: %.4f | Test %s: %.4f",
            name,
            selection_metric,
            candidate["cv_score"],
            selection_metric,
            candidate["test_metrics"][selection_metric],
        )

    champion_version = register_champion(best["model_info"], params)

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("champion", "true")

    logger.info(
        "Selected best model: %s (registered as %s v%s @%s)",
        best_model_name,
        params["mlflow"]["registered_model_name"],
        champion_version,
        params["mlflow"]["champion_alias"],
    )

    # ==========================================================
    # 12. SHAP EXPLAINABILITY (for the champion model)
    # ==========================================================

    logger.info("Starting SHAP explainability analysis.")

    shap_explainer = SHAPExplainer(best["model"]).fit(X_train)

    global_importance, shap_values = shap_explainer.explain_global(X_test)

    logger.info(
        "Top SHAP features:\n%s",
        global_importance.head(10).to_string(index=False),
    )

    global_importance.to_csv("global_shap_importance.csv", index=False)

    customer_explanation = shap_explainer.explain_customer(X_test.iloc[[0]])

    customer_explanation.to_csv("customer_shap_explanation.csv", index=False)

    plt.figure()

    shap.summary_plot(
        shap_values,
        shap_explainer.transform(X_test),
        feature_names=shap_explainer.feature_names,
        show=False,
    )

    plt.tight_layout()
    plt.savefig("shap_summary.png", bbox_inches="tight")
    plt.close()

    logger.info("SHAP summary plot saved successfully.")

    # ==========================================================
    # 13. METRICS REPORT
    # ==========================================================

    metrics_report = {
        "best_model": best_model_name,
        "selection_metric": selection_metric,
        "models": {
            name: {
                f"cv_{selection_metric}": float(candidate["cv_score"]),
                **{
                    f"test_{k}": float(v)
                    for k, v in candidate["test_metrics"].items()
                },
            }
            for name, candidate in candidates.items()
        },
    }

    with open(REPORTS_DIR / "metrics.json", "w") as file:
        json.dump(metrics_report, file, indent=2)

    # ==========================================================
    # 14. FINAL OUTPUT
    # ==========================================================

    print("\n===== MODEL COMPARISON =====")

    for name, candidate in candidates.items():
        print(
            f"{name:<20} CV ROC-AUC: {candidate['cv_score']:.4f} | "
            f"Test ROC-AUC: {candidate['test_metrics']['roc_auc']:.4f}"
        )

    print(f"\nBest Model (by CV {selection_metric}): {best_model_name}")

    logger.info("Credit Risk ML pipeline completed successfully.")


if __name__ == "__main__":
    main()
