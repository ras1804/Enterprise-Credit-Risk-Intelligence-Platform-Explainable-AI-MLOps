import logging

import numpy as np
import pandas as pd
import shap


logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Generates global and customer-level SHAP explanations
    for the trained credit risk model.

    Supports:
    - Logistic Regression (LinearExplainer, needs background data)
    - XGBoost / tree models (TreeExplainer)

    SHAP values are expressed in log-odds of default: positive
    values push the customer towards default.
    """

    FEATURE_STEP_NAMES = ("features", "feature_engineering")

    def __init__(self, model):
        self.model = model
        self.explainer = None

        for step_name in self.FEATURE_STEP_NAMES:
            if step_name in model.named_steps:
                self.feature_engineering = model.named_steps[step_name]
                break
        else:
            raise ValueError(
                "Could not find FeatureEngineering step "
                "in the model pipeline."
            )

        self.final_model = model.named_steps["model"]
        self.feature_names = list(
            self.feature_engineering.preprocessor.get_feature_names_out()
        )

    @property
    def model_name(self) -> str:
        return type(self.final_model).__name__

    @property
    def requires_background(self) -> bool:
        return self.model_name == "LogisticRegression"

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw customer data using the fitted
        FeatureEngineering step of the pipeline.
        """

        return self.feature_engineering.transform(X)

    # Backwards-compatible alias
    _transform_data = transform

    def fit(self, X_background: pd.DataFrame = None):
        """
        Create the appropriate SHAP explainer for the model.

        X_background is raw (untransformed) training data. It is
        required for LogisticRegression, whose SHAP values are
        measured relative to the background mean, and optional
        for tree models.
        """

        logger.info("Creating SHAP explainer.")

        if self.requires_background:

            if X_background is None or len(X_background) < 2:
                raise ValueError(
                    "LinearExplainer needs representative "
                    "background data (e.g. a sample of the training "
                    "set). Fitting on a single customer makes every "
                    "SHAP value zero."
                )

            self.explainer = shap.LinearExplainer(
                self.final_model,
                self.transform(X_background),
            )

        else:
            self.explainer = shap.TreeExplainer(self.final_model)

        logger.info(
            "SHAP explainer created successfully for %s.",
            self.model_name,
        )

        return self

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """
        SHAP values for the positive (default) class,
        shape (n_samples, n_features).
        """

        if self.explainer is None:
            raise RuntimeError(
                "SHAPExplainer must be fitted before "
                "generating explanations."
            )

        values = self.explainer.shap_values(self.transform(X))

        # Older SHAP versions return one array per class.
        if isinstance(values, list):
            values = values[-1]

        values = np.asarray(values)

        # Some explainers return (n_samples, n_features, n_classes).
        if values.ndim == 3:
            values = values[:, :, -1]

        return values

    def explain_global(self, X: pd.DataFrame):
        """
        Generate global feature importance using
        mean absolute SHAP values.
        """

        logger.info("Generating global SHAP explanation.")

        shap_values = self.shap_values(X)

        importance = pd.DataFrame(
            {
                "feature": self.feature_names,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        ).sort_values("mean_abs_shap", ascending=False)

        logger.info("Global SHAP explanation generated.")

        return importance, shap_values

    def explain_customer(
        self,
        X_customer: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate a customer-level SHAP explanation for the
        first row of X_customer.
        """

        logger.info("Generating customer-level SHAP explanation.")

        shap_values = self.shap_values(X_customer.iloc[[0]])

        explanation = pd.DataFrame(
            {
                "feature": self.feature_names,
                "shap_value": shap_values[0],
            }
        )

        explanation["impact"] = np.select(
            [explanation["shap_value"] > 0, explanation["shap_value"] < 0],
            ["increases default risk", "decreases default risk"],
            default="no impact",
        )

        explanation = explanation.sort_values(
            "shap_value",
            key=abs,
            ascending=False,
        )

        logger.info("Customer-level SHAP explanation generated.")

        return explanation
