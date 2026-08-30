import logging

import pandas as pd
import shap


logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Generates global and customer-level SHAP explanations
    for the trained credit risk model.

    Supports:
    - Logistic Regression
    - XGBoost
    """

    def __init__(self, model):
        self.model = model
        self.explainer = None
        self.feature_names = None

        # Support both pipeline naming conventions
        if "features" in model.named_steps:
            self.feature_engineering = model.named_steps["features"]

        elif "feature_engineering" in model.named_steps:
            self.feature_engineering = model.named_steps[
                "feature_engineering"
            ]

        else:
            raise ValueError(
                "Could not find FeatureEngineering step "
                "in the model pipeline."
            )

        self.final_model = model.named_steps["model"]

    def _transform_data(self, X: pd.DataFrame):
        """
        Transform raw customer data using the fitted
        FeatureEngineering pipeline.
        """

        X_transformed = self.feature_engineering.transform(X)

        self.feature_names = (
            self.feature_engineering
            .preprocessor
            .get_feature_names_out()
        )

        return X_transformed

    def fit(self, X: pd.DataFrame):
        """
        Create the appropriate SHAP explainer based
        on the underlying model.
        """

        logger.info("Creating SHAP explainer.")

        X_transformed = self._transform_data(X)

        model_name = type(self.final_model).__name__

        if model_name == "LogisticRegression":

            self.explainer = shap.LinearExplainer(
                self.final_model,
                X_transformed,
            )

        else:
            # XGBoost and other tree-based models
            self.explainer = shap.TreeExplainer(
                self.final_model
            )

        logger.info(
            "SHAP explainer created successfully for %s.",
            model_name,
        )

        return self

    def explain_global(self, X: pd.DataFrame):
        """
        Generate global feature importance using
        mean absolute SHAP values.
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

        # Some SHAP versions return a list/array
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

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
        Generate a customer-level SHAP explanation.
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

        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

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