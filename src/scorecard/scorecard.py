import logging

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


logger = logging.getLogger(__name__)


MISSING_BIN = "Missing"


class WOETransformer(BaseEstimator, TransformerMixin):
    """
    Weight of Evidence transformer for credit scorecard modelling.

    WOE is calculated as:

        WOE = ln(% Good / % Bad)

    where:
        Good = non-default (loan_status = 0)
        Bad  = default     (loan_status = 1)

    Numeric features are binned into quantiles learned on the
    training data. The *same* bin edges are reused in ``transform``
    so that a value always maps to the WOE of the bin it fell into
    during fitting. Missing values get their own ``Missing`` bin.
    """

    def __init__(self, n_bins=10, smoothing=0.5):
        self.n_bins = n_bins
        self.smoothing = smoothing

    # ----------------------------------------------------------
    # Binning helpers
    # ----------------------------------------------------------

    def _learn_edges(self, values: pd.Series):

        non_missing = values.dropna()

        if non_missing.nunique() <= 1:
            return None

        _, edges = pd.qcut(
            non_missing,
            q=self.n_bins,
            duplicates="drop",
            retbins=True,
        )

        # Open-ended outer bins so unseen extremes still map.
        edges = edges.astype(float)
        edges[0] = -np.inf
        edges[-1] = np.inf

        return edges

    def _assign_bins(self, column: str, values: pd.Series) -> pd.Series:

        edges = self.bin_edges_.get(column)

        if edges is None:
            bins = values.astype(object).where(values.notna(), MISSING_BIN)
            return bins.astype(str)

        codes = pd.cut(
            values,
            bins=edges,
            labels=False,
            include_lowest=True,
        )

        return codes.map(
            lambda code: MISSING_BIN if pd.isna(code) else f"bin_{int(code)}"
        )

    # ----------------------------------------------------------
    # scikit-learn API
    # ----------------------------------------------------------

    def fit(self, X: pd.DataFrame, y):

        logger.info("Fitting WOE transformer.")

        X = X.reset_index(drop=True)
        y = pd.Series(np.asarray(y)).reset_index(drop=True)

        self.feature_names_in_ = X.columns.tolist()
        self.bin_edges_ = {}
        self.woe_maps_ = {}
        self.iv_ = {}

        for column in X.columns:

            if pd.api.types.is_numeric_dtype(X[column]):
                self.bin_edges_[column] = self._learn_edges(X[column])
            else:
                self.bin_edges_[column] = None

            bins = self._assign_bins(column, X[column])

            grouped = (
                pd.DataFrame({"bin": bins, "target": y})
                .groupby("bin")["target"]
                .agg(
                    good=lambda t: (t == 0).sum(),
                    bad=lambda t: (t == 1).sum(),
                )
            )

            number_of_bins = len(grouped)

            good_distribution = (grouped["good"] + self.smoothing) / (
                grouped["good"].sum() + self.smoothing * number_of_bins
            )

            bad_distribution = (grouped["bad"] + self.smoothing) / (
                grouped["bad"].sum() + self.smoothing * number_of_bins
            )

            woe = np.log(good_distribution / bad_distribution)

            iv = ((good_distribution - bad_distribution) * woe).sum()

            self.woe_maps_[column] = woe.to_dict()
            self.iv_[column] = float(iv)

            logger.info("Calculated IV for %s: %.4f", column, iv)

        logger.info("WOE transformer fitted successfully.")

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:

        logger.info("Transforming features using WOE.")

        transformed = pd.DataFrame(index=X.index)

        for column in self.feature_names_in_:

            bins = self._assign_bins(column, X[column])

            # Unseen categories get a neutral WOE of 0.
            transformed[column] = (
                bins.map(self.woe_maps_[column]).astype(float).fillna(0.0)
            )

        return transformed

    def get_iv(self) -> pd.Series:

        return pd.Series(self.iv_, name="information_value").sort_values(
            ascending=False
        )


class CreditScorecard:
    """
    Traditional credit scorecard.

    Converts probability of default (PD) into a points-based score:

        score = base_score + (pdo / ln 2) * ln(odds / base_odds)
        odds  = (1 - PD) / PD          (good : bad)

    Higher score = lower credit risk.

    Risk ratings are defined as PD bands (``rating_bands``) and
    converted to score cut-offs with the same formula, so the rating
    is always consistent with the score and the PD.
    """

    DEFAULT_RATING_BANDS = [
        {"max_pd": 0.05, "rating": "Low Risk"},
        {"max_pd": 0.15, "rating": "Moderate Risk"},
        {"max_pd": 0.30, "rating": "High Risk"},
        {"max_pd": 1.00, "rating": "Very High Risk"},
    ]

    def __init__(
        self,
        base_score=600,
        base_odds=50,
        pdo=20,
        rating_bands=None,
    ):

        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo
        self.rating_bands = sorted(
            rating_bands or self.DEFAULT_RATING_BANDS,
            key=lambda band: band["max_pd"],
        )

        if self.rating_bands[-1]["max_pd"] < 1.0:
            raise ValueError(
                "The last rating band must cover PD up to 1.0."
            )

    @classmethod
    def from_params(cls, params: dict) -> "CreditScorecard":

        config = params.get("scorecard", {})

        return cls(
            base_score=config.get("base_score", 600),
            base_odds=config.get("base_odds", 50),
            pdo=config.get("pdo", 20),
            rating_bands=config.get("rating_bands"),
        )

    def probability_to_score(self, probability):

        probability = np.clip(probability, 0.0001, 0.9999)

        odds = (1 - probability) / probability

        factor = self.pdo / np.log(2)

        return self.base_score + factor * np.log(odds / self.base_odds)

    def rating_thresholds(self) -> list[tuple[float, str]]:
        """
        Minimum score for each rating, best rating first.
        The worst band has no lower bound (-inf).
        """

        thresholds = []

        for band in self.rating_bands[:-1]:
            thresholds.append(
                (float(self.probability_to_score(band["max_pd"])), band["rating"])
            )

        thresholds.append((-np.inf, self.rating_bands[-1]["rating"]))

        return thresholds

    def score_to_rating(self, score):

        for min_score, rating in self.rating_thresholds():
            if score >= min_score:
                return rating

        return self.rating_bands[-1]["rating"]

    def probability_to_rating(self, probability):

        return self.score_to_rating(self.probability_to_score(probability))
