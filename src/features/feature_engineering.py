import logging

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class FeatureEngineering(BaseEstimator, TransformerMixin):
    """
    Responsible for transforming validated data into
    machine-learning-ready features.

    Follows the scikit-learn estimator contract: ``__init__`` only
    stores hyper-parameters, and all learned state (the fitted
    ``preprocessor``) is created in ``fit``. This keeps the
    transformer safe to ``clone`` inside cross-validation.
    """

    NUMERIC_COLUMNS = [
        "person_age",
        "person_income",
        "person_income_log",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]

    CATEGORICAL_COLUMNS = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]

    def __init__(self, params: dict):
        self.params = params

    # ----------------------------------------------------------
    # Pre-processing construction
    # ----------------------------------------------------------

    def _build_preprocessor(self) -> ColumnTransformer:

        missing_config = self.params["feature_engineering"]["missing_values"]

        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy=missing_config["numeric_strategy"]
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy=missing_config["categorical_strategy"]
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, self.NUMERIC_COLUMNS),
                (
                    "categorical",
                    categorical_pipeline,
                    self.CATEGORICAL_COLUMNS,
                ),
            ],
            remainder="drop",
        )

    # ----------------------------------------------------------
    # Data cleaning (rule based, applied before the split)
    # ----------------------------------------------------------

    def remove_duplicates(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        duplicate_count = df.duplicated().sum()

        if duplicate_count == 0:
            logger.info("No duplicate rows found.")
            return df

        logger.info(
            "Removing %d duplicate rows (%.2f%% of dataset).",
            duplicate_count,
            (duplicate_count / len(df)) * 100,
        )

        df = df.drop_duplicates().reset_index(drop=True)

        logger.info(
            "Dataset shape after duplicate removal: %s",
            df.shape,
        )

        return df

    def remove_invalid_records(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Drop records that break the business rules defined in the
        ``validation`` section of params.yaml. These are the same
        rules that ``DataValidation`` reports on.

        Missing values are *not* treated as invalid; they are
        imputed later inside the model pipeline.
        """

        logger.info("Checking for invalid records to remove.")

        initial_rows = len(df)

        rules = self.params["validation"]

        emp_length = df["person_emp_length"]
        int_rate = df["loan_int_rate"]
        cred_hist = df["cb_person_cred_hist_length"]

        invalid_mask = (
            (df["person_age"] < rules["min_age"])
            | (df["person_age"] > rules["max_age"])
            | (df["person_income"] < rules["min_income"])
            | (
                emp_length.notna()
                & (
                    (emp_length < 0)
                    | (emp_length > rules["max_emp_length"])
                    | (emp_length > df["person_age"])
                )
            )
            | (
                int_rate.notna()
                & (
                    (int_rate < 0)
                    | (int_rate > rules["max_interest_rate"])
                )
            )
            | (df["loan_amnt"] < rules["min_loan_amount"])
            | (
                cred_hist.notna()
                & (
                    (cred_hist < 0)
                    | (cred_hist > df["person_age"])
                )
            )
        )

        invalid_count = int(invalid_mask.sum())

        if invalid_count == 0:
            logger.info("No invalid records found.")
            return df

        df = df.loc[~invalid_mask].reset_index(drop=True)

        logger.warning(
            "Removed %d invalid records (%.2f%% of dataset).",
            invalid_count,
            (invalid_count / initial_rows) * 100,
        )

        logger.info(
            "Dataset shape after invalid-record removal: %s",
            df.shape,
        )

        return df

    # ----------------------------------------------------------
    # Feature creation
    # ----------------------------------------------------------

    def _create_features(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:

        X = X.copy()

        X["person_income_log"] = np.log1p(X["person_income"])

        return X

    # ----------------------------------------------------------
    # scikit-learn API
    # ----------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ):

        logger.info("Fitting feature engineering pipeline.")

        X = self._create_features(X)

        self.preprocessor = self._build_preprocessor()
        self.preprocessor.fit(X)

        logger.info("Feature engineering pipeline fitted successfully.")

        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:

        X = self._create_features(X)

        X_transformed = self.preprocessor.transform(X)

        return pd.DataFrame(
            X_transformed,
            columns=self.get_feature_names_out(),
            index=X.index,
        )

    def get_feature_names_out(self, input_features=None):

        return self.preprocessor.get_feature_names_out()
