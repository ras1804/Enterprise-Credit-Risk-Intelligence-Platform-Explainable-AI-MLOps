import pandas as pd

from src.features.feature_engineering import FeatureEngineering
from src.utils.config import load_params


def test_create_features():
    params = load_params()

    transformer = FeatureEngineering(params)

    data = pd.DataFrame(
        {
            "person_age": [25],
            "person_income": [50000],
            "person_emp_length": [3],
            "loan_amnt": [10000],
            "loan_int_rate": [10],
            "loan_percent_income": [0.2],
            "cb_person_cred_hist_length": [5],
            "person_home_ownership": ["RENT"],
            "loan_intent": ["PERSONAL"],
            "loan_grade": ["B"],
            "cb_person_default_on_file": ["N"],
        }
    )

    result = transformer._create_features(data)

    assert "person_income_log" in result.columns
    assert result["person_income_log"].notna().all()

def _raw_frame():
    return pd.DataFrame(
        {
            "person_age": [25, 40, 33, 22],
            "person_income": [50000, 80000, 42000, 30000],
            "person_home_ownership": ["RENT", "MORTGAGE", "OWN", "RENT"],
            "person_emp_length": [3.0, None, 10.0, 1.0],
            "loan_intent": ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE"],
            "loan_grade": ["B", "A", "C", "D"],
            "loan_amnt": [10000, 5000, 8000, 3000],
            "loan_int_rate": [10.0, 7.5, None, 15.0],
            "loan_percent_income": [0.2, 0.06, 0.19, 0.1],
            "cb_person_default_on_file": ["N", "N", "Y", "N"],
            "cb_person_cred_hist_length": [5, 12, 8, 2],
        }
    )


def test_fit_transform_imputes_and_encodes():
    from sklearn.base import clone

    transformer = FeatureEngineering(load_params())
    data = _raw_frame()

    result = clone(transformer).fit(data).transform(data)

    assert not result.isna().any().any()
    assert "numeric__person_income_log" in result.columns
    assert "categorical__loan_grade_A" in result.columns


def test_remove_invalid_records_matches_validation_rules():
    transformer = FeatureEngineering(load_params())
    data = _raw_frame()

    data.loc[0, "person_emp_length"] = -1        # negative
    data.loc[1, "loan_int_rate"] = -5.0          # negative
    data.loc[2, "cb_person_cred_hist_length"] = 50  # longer than age

    cleaned = transformer.remove_invalid_records(data)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "person_age"] == 22
