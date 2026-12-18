import numpy as np
import pandas as pd
import pytest

from src.scorecard.scorecard import CreditScorecard, WOETransformer


@pytest.fixture
def scorecard():
    return CreditScorecard(base_score=600, base_odds=50, pdo=20)


def test_base_odds_maps_to_base_score(scorecard):
    # odds 50:1 -> PD = 1 / 51
    assert scorecard.probability_to_score(1 / 51) == pytest.approx(600)


def test_doubling_odds_adds_pdo(scorecard):
    p1 = 1 / 51            # odds 50
    p2 = 1 / 101           # odds 100
    diff = scorecard.probability_to_score(p2) - scorecard.probability_to_score(p1)
    assert diff == pytest.approx(20)


def test_higher_pd_gives_lower_score(scorecard):
    assert scorecard.probability_to_score(0.4) < scorecard.probability_to_score(0.1)


@pytest.mark.parametrize(
    "pd_value, expected",
    [
        (0.02, "Low Risk"),
        (0.05, "Low Risk"),
        (0.10, "Moderate Risk"),
        (0.20, "High Risk"),
        (0.60, "Very High Risk"),
    ],
)
def test_rating_is_consistent_with_pd_bands(scorecard, pd_value, expected):
    assert scorecard.probability_to_rating(pd_value) == expected


def test_woe_transform_reuses_training_bins():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=1000)})
    y = (X["x"] + rng.normal(scale=0.5, size=1000) > 0).astype(int)

    woe = WOETransformer(n_bins=5).fit(X, y)

    # A single row must get the same WOE as in the full training data,
    # which only works if the fitted bin edges are reused.
    full = woe.transform(X)
    single = woe.transform(X.iloc[[10]])

    assert single.iloc[0, 0] == pytest.approx(full.iloc[10, 0])
    assert woe.get_iv()["x"] > 0.1


def test_woe_handles_missing_and_categorical():
    X = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0, np.nan, 7.0, 8.0],
            "cat": ["A", "B", "A", "B", "A", "B", "A", "B"],
        }
    )
    y = pd.Series([0, 0, 1, 0, 1, 1, 0, 1])

    woe = WOETransformer(n_bins=2).fit(X, y)

    assert "Missing" in woe.woe_maps_["num"]
    assert set(woe.get_iv().index) == {"num", "cat"}

    unseen = woe.transform(pd.DataFrame({"num": [np.nan], "cat": ["Z"]}))
    assert unseen["cat"].iloc[0] == 0.0
    assert unseen["num"].iloc[0] == pytest.approx(woe.woe_maps_["num"]["Missing"])
