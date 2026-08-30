import logging
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


logger = logging.getLogger(__name__)


class WOETransformer(BaseEstimator, TransformerMixin):
    """
    Weight of Evidence transformer for credit scorecard modelling.

    WOE is calculated as:

        WOE = ln(% Good / % Bad)

    where:
        Good = non-default (loan_status = 0)
        Bad  = default     (loan_status = 1)
    """

    def __init__(self, n_bins=10, smoothing=0.5):
        self.n_bins = n_bins
        self.smoothing = smoothing
        self.woe_maps_ = {}
        self.iv_ = {}

    def fit(self, X, y):

        logger.info("Fitting WOE transformer.")

        X = X.copy()
        y = pd.Series(y).reset_index(drop=True)
        X = X.reset_index(drop=True)

        self.feature_names_in_ = X.columns.tolist()

        for column in X.columns:

            data = pd.DataFrame({
                "feature": X[column],
                "target": y
            })

            # Create bins for numerical variables
            if pd.api.types.is_numeric_dtype(data["feature"]):

                try:
                    data["bin"] = pd.qcut(
                        data["feature"],
                        q=self.n_bins,
                        duplicates="drop"
                    )

                except ValueError:
                    data["bin"] = data["feature"]

            else:
                data["bin"] = data["feature"].astype(str)

            # Calculate good and bad counts
            grouped = data.groupby(
                "bin",
                observed=False
            )["target"].agg(
                good=lambda x: (x == 0).sum(),
                bad=lambda x: (x == 1).sum()
            )

            total_good = grouped["good"].sum()
            total_bad = grouped["bad"].sum()

            number_of_bins = len(grouped)

            good_distribution = (
                grouped["good"] + self.smoothing
            ) / (
                total_good + self.smoothing * number_of_bins
            )

            bad_distribution = (
                grouped["bad"] + self.smoothing
            ) / (
                total_bad + self.smoothing * number_of_bins
            )

            woe = np.log(
                good_distribution / bad_distribution
            )

            iv = (
                (good_distribution - bad_distribution)
                * woe
            ).sum()

            self.woe_maps_[column] = woe.to_dict()
            self.iv_[column] = iv

            logger.info(
                "Calculated IV for %s: %.4f",
                column,
                iv
            )

        logger.info("WOE transformer fitted successfully.")

        return self

    def transform(self, X):

        logger.info("Transforming features using WOE.")

        X = X.copy()

        transformed = pd.DataFrame(
            index=X.index
        )

        for column in X.columns:

            if pd.api.types.is_numeric_dtype(X[column]):

                try:
                    bins = pd.qcut(
                        X[column],
                        q=self.n_bins,
                        duplicates="drop"
                    )
                except ValueError:
                    bins = X[column]

            else:
                bins = X[column].astype(str)

            transformed[column] = bins.map(
                self.woe_maps_[column]
            )

            # Handle unseen/missing bins
            transformed[column] = (
                transformed[column]
                .fillna(0.0)
            )

        return transformed

    def get_iv(self):

        return pd.Series(
            self.iv_
        ).sort_values(
            ascending=False
        )


class CreditScorecard:
    """
    Traditional credit scorecard.

    Converts probability of default into a credit score.

    Higher score = lower credit risk.
    """

    def __init__(
        self,
        base_score=600,
        base_odds=50,
        pdo=20
    ):

        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo

    def probability_to_score(self, probability):

        probability = np.clip(
            probability,
            0.0001,
            0.9999
        )

        odds = (
            (1 - probability)
            / probability
        )

        factor = (
            self.pdo
            / np.log(2)
        )

        score = (
            self.base_score
            + factor
            * np.log(
                odds / self.base_odds
            )
        )

        return score

    def score_to_rating(self, score):

        if score >= 700:
            return "Low Risk"

        elif score >= 650:
            return "Moderate Risk"

        elif score >= 600:
            return "High Risk"

        else:
            return "Very High Risk"