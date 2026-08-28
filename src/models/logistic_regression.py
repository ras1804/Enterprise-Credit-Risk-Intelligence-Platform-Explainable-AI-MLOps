import logging

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.feature_engineering import FeatureEngineering


logger = logging.getLogger(__name__)


def build_logistic_regression_pipeline(params: dict) -> Pipeline:

    feature_engineering = FeatureEngineering(params)

    model = LogisticRegression(
        max_iter=1000,
        random_state=params["training"]["random_state"],
    )

    pipeline = Pipeline(
        steps=[
            ("features", feature_engineering),
            ("model", model),
        ]
    )

    logger.info("Logistic Regression pipeline created.")

    return pipeline