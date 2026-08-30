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