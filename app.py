import io
import logging

import mlflow
import mlflow.sklearn
import pandas as pd
import streamlit as st
from mlflow.tracking import MlflowClient

from src.explainability.shap_explainer import SHAPExplainer
from src.scorecard.scorecard import CreditScorecard
from src.utils.config import configure_mlflow, load_params


# ==========================================================
# LOGGING / CONFIGURATION
# ==========================================================

logger = logging.getLogger(__name__)

PARAMS = load_params()
configure_mlflow(PARAMS)

REGISTERED_MODEL_NAME = PARAMS["mlflow"]["registered_model_name"]
CHAMPION_ALIAS = PARAMS["mlflow"]["champion_alias"]
SHAP_BACKGROUND_ARTIFACT = "shap/background_sample.csv"

RULES = PARAMS["validation"]
CATEGORIES = RULES["allowed_categories"]

RISK_STYLES = {
    "Low Risk": st.success,
    "Moderate Risk": st.info,
    "High Risk": st.warning,
    "Very High Risk": st.error,
}


# ==========================================================
# STREAMLIT CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Credit Risk Intelligence Platform",
    page_icon="💳",
    layout="wide",
)


# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    """
    Load the champion model selected by main.py from the
    MLflow Model Registry.
    """

    logger.info(
        "Loading %s@%s from MLflow.",
        REGISTERED_MODEL_NAME,
        CHAMPION_ALIAS,
    )

    try:
        version = MlflowClient().get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            CHAMPION_ALIAS,
        )
    except mlflow.exceptions.MlflowException as error:
        raise RuntimeError(
            f"No '{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}' model found "
            "in the MLflow registry. Run `python main.py` to train "
            "and register the models first."
        ) from error

    model = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
    )

    logger.info(
        "Loaded %s version %s (run %s).",
        REGISTERED_MODEL_NAME,
        version.version,
        version.run_id,
    )

    return model, version


@st.cache_resource
def load_explainer(_model, run_id: str):

    explainer = SHAPExplainer(_model)

    background = None

    if explainer.requires_background:
        background = pd.read_csv(
            io.StringIO(
                mlflow.artifacts.load_text(
                    f"runs:/{run_id}/{SHAP_BACKGROUND_ARTIFACT}"
                )
            )
        )

    return explainer.fit(background)


# ==========================================================
# PAGE HEADER
# ==========================================================

st.title("💳 Enterprise Credit Risk Intelligence Platform")

st.markdown(
    """
    **Explainable AI-powered credit risk assessment**

    Enter customer and loan information below to estimate
    probability of default, credit score, and risk level.
    """
)

st.divider()

try:
    model, model_version = load_model()

except Exception as e:
    st.error("Unable to load the trained model from MLflow.")
    st.exception(e)
    st.stop()

st.caption(
    f"Model: {type(model.named_steps['model']).__name__} · "
    f"{REGISTERED_MODEL_NAME} v{model_version.version} @{CHAMPION_ALIAS}"
)


# ==========================================================
# CUSTOMER INPUT
# ==========================================================

st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    person_age = st.number_input(
        "Age",
        min_value=RULES["min_age"],
        max_value=RULES["max_age"],
        value=30,
    )

    person_income = st.number_input(
        "Annual Income",
        min_value=1000,
        value=60000,
        step=1000,
    )

    person_home_ownership = st.selectbox(
        "Home Ownership",
        CATEGORIES["person_home_ownership"],
    )

    person_emp_length = st.number_input(
        "Employment Length (years)",
        min_value=0.0,
        max_value=float(RULES["max_emp_length"]),
        value=5.0,
    )

with col2:

    loan_intent = st.selectbox(
        "Loan Intent",
        CATEGORIES["loan_intent"],
    )

    loan_grade = st.selectbox(
        "Loan Grade",
        CATEGORIES["loan_grade"],
    )

    loan_amnt = st.number_input(
        "Loan Amount",
        min_value=max(500, RULES["min_loan_amount"]),
        value=10000,
        step=500,
    )

    loan_int_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=float(RULES["max_interest_rate"]),
        value=10.0,
        step=0.1,
    )

with col3:

    cb_person_default_on_file = st.selectbox(
        "Previous Default on File",
        sorted(CATEGORIES["cb_person_default_on_file"]),  # "N" first
    )

    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (years)",
        min_value=0,
        max_value=60,
        value=5,
    )

    # Derived exactly as in the training data, so it can never
    # contradict the loan amount and income entered above.
    loan_percent_income = round(loan_amnt / person_income, 2)

    st.metric("Loan % of Income", f"{loan_percent_income:.0%}")


# ==========================================================
# INPUT CONSISTENCY CHECKS (same rules as training data)
# ==========================================================

input_errors = []

if person_emp_length > person_age:
    input_errors.append("Employment length cannot exceed age.")

if cb_person_cred_hist_length > person_age:
    input_errors.append("Credit history length cannot exceed age.")

for error in input_errors:
    st.error(error)


# ==========================================================
# PREDICTION
# ==========================================================

st.divider()

predict_button = st.button(
    "🔍 Assess Credit Risk",
    type="primary",
    width="stretch",
    disabled=bool(input_errors),
)

if predict_button:

    customer_data = pd.DataFrame(
        {
            "person_age": [person_age],
            "person_income": [person_income],
            "person_home_ownership": [person_home_ownership],
            "person_emp_length": [person_emp_length],
            "loan_intent": [loan_intent],
            "loan_grade": [loan_grade],
            "loan_amnt": [loan_amnt],
            "loan_int_rate": [loan_int_rate],
            "loan_percent_income": [loan_percent_income],
            "cb_person_default_on_file": [cb_person_default_on_file],
            "cb_person_cred_hist_length": [cb_person_cred_hist_length],
        }
    )

    logger.info("Generating credit risk prediction.")

    # ------------------------------------------------------
    # DEFAULT PROBABILITY -> SCORE -> RATING
    # ------------------------------------------------------

    default_probability = float(model.predict_proba(customer_data)[0][1])

    scorecard = CreditScorecard.from_params(PARAMS)

    credit_score = scorecard.probability_to_score(default_probability)

    risk_rating = scorecard.score_to_rating(credit_score)

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    st.subheader("Credit Risk Assessment")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric("Probability of Default", f"{default_probability:.2%}")

    with result_col2:
        st.metric("Credit Score", f"{credit_score:.0f}")

    with result_col3:
        st.metric("Risk Rating", risk_rating)

    RISK_STYLES.get(risk_rating, st.info)(f"Assessment: {risk_rating}")

    # ======================================================
    # SHAP EXPLANATION
    # ======================================================

    st.divider()

    st.subheader("🔎 Why did the model make this prediction?")

    st.caption(
        "SHAP values are in log-odds of default: positive values "
        "push the customer towards default."
    )

    try:

        shap_explainer = load_explainer(model, model_version.run_id)

        explanation = shap_explainer.explain_customer(customer_data)

        st.dataframe(
            explanation.head(10),
            width="stretch",
            hide_index=True,
        )

    except Exception as e:

        logger.exception("Failed to generate SHAP explanation.")

        st.warning("SHAP explanation could not be generated.")

        st.exception(e)
