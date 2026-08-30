import logging

import mlflow
import mlflow.sklearn
import pandas as pd
import streamlit as st

from src.explainability.shap_explainer import SHAPExplainer
from src.scorecard.scorecard import CreditScorecard


# ==========================================================
# LOGGING
# ==========================================================

logger = logging.getLogger(__name__)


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

    logger.info("Loading XGBoost model from MLflow.")

    model = mlflow.sklearn.load_model(
        "models:/m-a0134e2937d4460e9624dbc294115e0e"
    )

    logger.info("XGBoost model loaded successfully.")

    return model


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


# ==========================================================
# LOAD MODEL
# ==========================================================

try:

    model = load_model()
    # st.write("Loaded model type:", type(model))
    # st.write("Model:", model)

except Exception as e:

    st.error(
        "Unable to load the trained model from MLflow."
    )

    st.exception(e)

    st.stop()


# ==========================================================
# CUSTOMER INPUT
# ==========================================================

st.subheader("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    person_age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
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
        [
            "RENT",
            "OWN",
            "MORTGAGE",
            "OTHER",
        ],
    )

    person_emp_length = st.number_input(
        "Employment Length (years)",
        min_value=0.0,
        max_value=60.0,
        value=5.0,
    )


with col2:

    loan_intent = st.selectbox(
        "Loan Intent",
        [
            "PERSONAL",
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "HOMEIMPROVEMENT",
            "DEBTCONSOLIDATION",
        ],
    )

    loan_grade = st.selectbox(
        "Loan Grade",
        [
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
        ],
    )

    loan_amnt = st.number_input(
        "Loan Amount",
        min_value=500,
        value=10000,
        step=500,
    )

    loan_int_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=40.0,
        value=10.0,
        step=0.1,
    )


with col3:

    loan_percent_income = st.number_input(
        "Loan % of Income",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.01,
    )

    cb_person_default_on_file = st.selectbox(
        "Previous Default on File",
        [
            "N",
            "Y",
        ],
    )

    cb_person_cred_hist_length = st.number_input(
        "Credit History Length (years)",
        min_value=0,
        max_value=60,
        value=5,
    )


# ==========================================================
# PREDICTION
# ==========================================================

st.divider()

predict_button = st.button(
    "🔍 Assess Credit Risk",
    type="primary",
    use_container_width=True,
)


if predict_button:

    customer_data = pd.DataFrame(
        {
            "person_age": [person_age],
            "person_income": [person_income],
            "person_home_ownership": [
                person_home_ownership
            ],
            "person_emp_length": [
                person_emp_length
            ],
            "loan_intent": [loan_intent],
            "loan_grade": [loan_grade],
            "loan_amnt": [loan_amnt],
            "loan_int_rate": [loan_int_rate],
            "loan_percent_income": [
                loan_percent_income
            ],
            "cb_person_default_on_file": [
                cb_person_default_on_file
            ],
            "cb_person_cred_hist_length": [
                cb_person_cred_hist_length
            ],
        }
    )

    logger.info(
        "Generating credit risk prediction."
    )

    # ------------------------------------------------------
    # DEFAULT PROBABILITY
    # ------------------------------------------------------

    default_probability = model.predict_proba(
        customer_data
    )[0][1]

    # ------------------------------------------------------
    # CREDIT SCORE
    # ------------------------------------------------------

    scorecard = CreditScorecard()

    credit_score = scorecard.probability_to_score(
        default_probability
    )

    risk_rating = scorecard.score_to_rating(
        credit_score
    )

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    st.subheader("Credit Risk Assessment")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Probability of Default",
            f"{default_probability:.2%}",
        )

    with result_col2:

        st.metric(
            "Credit Score",
            f"{credit_score:.0f}",
        )

    with result_col3:

        st.metric(
            "Risk Rating",
            risk_rating,
        )

    if default_probability >= 0.5:

        st.error(
            "⚠️ High Default Risk"
        )

    else:

        st.success(
            "✅ Lower Default Risk"
        )

    # ======================================================
    # SHAP EXPLANATION
    # ======================================================

    st.divider()

    st.subheader(
        "🔎 Why did the model make this prediction?"
    )

    try:

        shap_explainer = SHAPExplainer(model)

        # We need the explainer to know the transformed
        # feature representation used by the XGBoost model.

        shap_explainer.fit(customer_data)

        explanation = (
            shap_explainer.explain_customer(
                customer_data
            )
        )

        st.dataframe(
            explanation.head(10),
            use_container_width=True,
            hide_index=True,
        )

    except Exception as e:

        logger.exception(
            "Failed to generate SHAP explanation."
        )

        st.warning(
            "SHAP explanation could not be generated."
        )

        st.exception(e)