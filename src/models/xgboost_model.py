import logging

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from src.features.feature_engineering import FeatureEngineering


logger = logging.getLogger(__name__)


def build_xgboost_pipeline(params: dict) -> Pipeline:
    """
    Build the XGBoost machine learning pipeline.
    """

    feature_engineering = FeatureEngineering(params)

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=params["xgboost"]["search"]["random_state"],
        n_jobs=params["xgboost"]["search"]["n_jobs"],
    )

    pipeline = Pipeline(
        steps=[
            ("feature_engineering", feature_engineering),
            ("model", model),
        ]
    )

    logger.info("XGBoost pipeline created.")

    return pipeline


def optimize_xgboost(
    pipeline: Pipeline,
    X_train,
    y_train,
    params: dict,
):
    """
    Perform hyperparameter optimization for XGBoost.
    """

    search_params = params["xgboost"]["parameters"]

    search_config = params["xgboost"]["search"]

    logger.info(
        "Starting XGBoost hyperparameter optimization."
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={
            "model__n_estimators": search_params["n_estimators"],
            "model__max_depth": search_params["max_depth"],
            "model__learning_rate": search_params["learning_rate"],
            "model__subsample": search_params["subsample"],
            "model__colsample_bytree": search_params[
                "colsample_bytree"
            ],
            "model__min_child_weight": search_params[
                "min_child_weight"
            ],
        },
        n_iter=search_config["n_iter"],
        cv=search_config["cv"],
        scoring=search_config["scoring"],
        random_state=search_config["random_state"],
        n_jobs=search_config["n_jobs"],
        verbose=1,
    )

    search.fit(X_train, y_train)

    logger.info(
        "XGBoost hyperparameter optimization completed."
    )

    logger.info(
        "Best XGBoost parameters: %s",
        search.best_params_,
    )

    logger.info(
        "Best cross-validation ROC-AUC: %.4f",
        search.best_score_,
    )

    return search