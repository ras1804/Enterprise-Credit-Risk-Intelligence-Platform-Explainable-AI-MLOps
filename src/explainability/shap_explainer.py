import logging

import matplotlib.pyplot as plt
import pandas as pd
import shap


logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Generates global and customer-level SHAP explanations
    for the trained XGBoost credit risk model.
    """

    def __init__(self, model):
        self.model = model
        self.explainer = None
        self.feature_names = None

    def _transform_data(self, X: pd.DataFrame):
        """
        Transform raw customer data using the fitted
        feature engineering pipeline.
        """

        feature_engineering = self.model.named_steps[
            "feature_engineering"
        ]

        X_transformed = feature_engineering.transform(X)

        self.feature_names = (
            feature_engineering.preprocessor
            .get_feature_names_out()
        )

        return X_transformed

    def fit(self, X: pd.DataFrame):
        """
        Create the SHAP TreeExplainer for the
        XGBoost model.
        """

        logger.info("Creating SHAP explainer.")

        X_transformed = self._transform_data(X)

        xgboost_model = self.model.named_steps["model"]

        self.explainer = shap.TreeExplainer(
            xgboost_model
        )

        logger.info(
            "SHAP explainer created successfully."
        )

        return self

    def explain_global(self, X: pd.DataFrame):
        """
        Calculate global feature importance based
        on mean absolute SHAP values.
        """

        if self.explainer is None:
            raise RuntimeError(
                "SHAPExplainer must be fitted before "
                "generating explanations."
            )

        logger.info(
            "Generating global SHAP explanation."
        )

        X_transformed = self._transform_data(X)

        shap_values = self.explainer.shap_values(
            X_transformed
        )

        importance = pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean_abs_shap": (
                    abs(shap_values).mean(axis=0)
                ),
            }
        )

        importance = importance.sort_values(
            "mean_abs_shap",
            ascending=False,
        )

        logger.info(
            "Global SHAP explanation generated."
        )

        return importance, shap_values

    def explain_customer(
        self,
        X_customer: pd.DataFrame,
    ):
        """
        Generate a local SHAP explanation for
        an individual customer.
        """

        if self.explainer is None:
            raise RuntimeError(
                "SHAPExplainer must be fitted before "
                "generating explanations."
            )

        logger.info(
            "Generating customer-level SHAP explanation."
        )

        X_transformed = self._transform_data(
            X_customer
        )

        shap_values = self.explainer.shap_values(
            X_transformed
        )

        explanation = pd.DataFrame(
            {
                "feature": self.feature_names,
                "shap_value": shap_values[0],
            }
        )

        explanation["impact"] = explanation[
            "shap_value"
        ].apply(
            lambda value:
            "increases default risk"
            if value > 0
            else "decreases default risk"
        )

        explanation = explanation.sort_values(
            "shap_value",
            key=abs,
            ascending=False,
        )

        logger.info(
            "Customer-level SHAP explanation generated."
        )

        return explanation