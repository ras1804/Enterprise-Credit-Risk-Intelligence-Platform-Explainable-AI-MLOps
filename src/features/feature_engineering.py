import logging

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)


class FeatureEngineering(BaseEstimator, TransformerMixin):
    """
    Responsible for transforming validated data into
    machine-learning-ready features.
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

        numeric_strategy = self.params[
            "feature_engineering"
        ]["missing_values"]["numeric_strategy"]

        self.numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy=numeric_strategy),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )

        self.categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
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

        self.preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    self.numeric_pipeline,
                    self.NUMERIC_COLUMNS,
                ),
                (
                    "categorical",
                    self.categorical_pipeline,
                    self.CATEGORICAL_COLUMNS,
                ),
            ],
            remainder="drop",
        )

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

        df = (
            df
            .drop_duplicates()
            .reset_index(drop=True)
        )

        logger.info(
            "Dataset shape after duplicate removal: %s",
            df.shape,
        )

        return df

    def remove_invalid_records(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        logger.info("Checking for invalid records to remove.")

        initial_rows = len(df)

        min_age = self.params["validation"]["min_age"]
        max_age = self.params["validation"]["max_age"]
        min_income = self.params["validation"]["min_income"]
        max_emp_length = self.params["validation"]["max_emp_length"]
        max_interest_rate = self.params["validation"]["max_interest_rate"]
        min_loan_amount = self.params["validation"]["min_loan_amount"]

        invalid_mask = (
            (df["person_age"] < min_age)
            | (df["person_age"] > max_age)

            | (df["person_income"] < min_income)

            | (
                df["person_emp_length"].notna()
                & (
                    df["person_emp_length"]
                    > max_emp_length
                )
            )

            | (
                df["loan_int_rate"].notna()
                & (
                    df["loan_int_rate"]
                    > max_interest_rate
                )
            )

            | (
                df["loan_amnt"]
                < min_loan_amount
            )

            | (
                df["cb_person_cred_hist_length"].notna()
                & (
                    (df["cb_person_cred_hist_length"] < 0)
                    | (
                        df["cb_person_cred_hist_length"]
                        > df["person_age"]
                    )
                )
            )
        )

        invalid_count = invalid_mask.sum()

        if invalid_count == 0:
            logger.info("No invalid records found.")
            return df

        df = (
            df.loc[~invalid_mask]
            .reset_index(drop=True)
        )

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

    def _create_features(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:

        X = X.copy()

        X["person_income_log"] = np.log1p(
            X["person_income"]
        )

        return X

    def fit(
        self,
        X: pd.DataFrame,
        y = None,
    ):

        logger.info(
            "Fitting feature engineering pipeline."
        )

        X = self._create_features(X)

        self.preprocessor.fit(X)

        logger.info(
            "Feature engineering pipeline fitted successfully."
        )

        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:

        logger.info(
            "Transforming dataset."
        )

        X = self._create_features(X)

        X_transformed = self.preprocessor.transform(X)

        feature_names = self.preprocessor.get_feature_names_out()

        return pd.DataFrame(
            X_transformed,
            columns=feature_names,
            index=X.index,
        )


    # def fit_transform(
    #     self,
    #     X: pd.DataFrame,
    #     y=None,
    # ) -> pd.DataFrame:

    #     self.fit(X,y)

    #     return self.transform(X)