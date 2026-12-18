import pandas as pd
import logging
# import src.utils.logger 


logger = logging.getLogger(__name__)
class DataValidation:

    REQUIRED_COLUMNS = [
        "person_age",
        "person_income",
        "person_home_ownership",
        "person_emp_length",
        "loan_intent",
        "loan_grade",
        "loan_amnt",
        "loan_int_rate",
        "loan_status",
        "loan_percent_income",
        "cb_person_default_on_file",
        "cb_person_cred_hist_length",
    ]

    def __init__(self, df: pd.DataFrame,params: dict):
        self.df = df
        self.params = params
        self.min_age = self.params["validation"]["min_age"]
        self.max_age = self.params["validation"]["max_age"]
        self.min_income = self.params["validation"]["min_income"]
        self.max_emp_length = self.params["validation"]["max_emp_length"]
        self.allowed_categories = self.params["validation"]["allowed_categories"]



    def run(self):
        logger.info("Starting data validation")

        self._check_empty()
        self._check_columns()
        self._check_duplicates()
        self._check_missing_values()
        self._check_age()
        self._check_income()
        self._check_employment_length()
        self._validate_categorical_columns()
        self._check_interest_rate()
        self._check_credit_history()
        self._check_loan_amount()

        logger.info("Data validation completed successfully")

        return self.df

    def _check_empty(self):
        if self.df.empty:
            logger.error("Dataset is empty.")
            raise ValueError("Dataset is empty.")
            

    def _check_columns(self):
        missing_columns = [
            cols 
            for cols in self.REQUIRED_COLUMNS
            if cols not in self.df.columns
        ]
        if missing_columns:
            logger.error(f"Missing columns: {missing_columns}")
            raise ValueError(f"Missing columns: {missing_columns}")
            

    def _check_duplicates(self):
        duplicates = self.df.duplicated().sum()
        if duplicates>0:
            logger.warning(f"Found {duplicates} duplicate rows")
            
    def _check_missing_values(self):
        missing_count = self.df.isnull().sum()
        missing_count = missing_count[missing_count > 0]
        missing_values = pd.DataFrame(
            {
                "missing_count": missing_count,
                "missing_percent": (missing_count / len(self.df)) * 100,
            }
        )
        if not missing_values.empty:
            logger.warning(
                f"Missing values detected:\n{missing_values}"
            )

    def _check_age(self):
        invalid_age = self.df[
            (self.df["person_age"]<self.min_age)
            | (self.df["person_age"]>self.max_age)
        ]

        self._log_validation_issues(
             invalid_df=invalid_age,
             issue_name="invalid age values",
             sample_columns=[
                 "person_age",
                 "person_income",
                 "loan_amnt",
              ],
        )
           
    def _check_income(self):
        invalid_income = self.df[
            self.df["person_income"]<self.min_income
        ]

        self._log_validation_issues(
            invalid_df=invalid_income,
            issue_name="negative income values",
            sample_columns=[
                "person_age",
                "person_income",
                "loan_amnt",
            ],
        )


    def _check_employment_length(self):
        invalid_employment = self.df[
            (self.df["person_emp_length"]<0)
            | (self.df["person_emp_length"]>self.max_emp_length)
            | (self.df["person_emp_length"]>self.df["person_age"])
        ]

        self._log_validation_issues(
            invalid_df=invalid_employment,
            issue_name="invalid employment length",
            sample_columns=[
                "person_age",
                "person_emp_length",
                "person_income",
            ],
        )

    def _log_validation_issues(self, invalid_df: pd.DataFrame, issue_name:str, sample_columns: list[str]):
        if invalid_df.empty:
            return

        percentage = (
            len(invalid_df) / len(self.df)
        ) * 100

        logger.warning(
            "Found %d records with %s (%.2f%% of dataset).",
            len(invalid_df),
            issue_name,
            percentage
        )

        logger.warning(
            "sample records:\n%s",
            invalid_df[sample_columns].head()
        )

    def _validate_categorical_columns(self):
        for column, allowed_values in self.allowed_categories.items():
            invalid_rows = self.df[
                self.df[column].notna()
                &
                ~self.df[column].isin(allowed_values)
            ]

            self._log_validation_issues(
                invalid_df = invalid_rows,
                issue_name = f"invalid values in {column}",
                sample_columns = [column],
            )

    def _check_interest_rate(self):
        max_interest_rate = self.params["validation"]["max_interest_rate"]

        invalid_interest = self.df[
            self.df["loan_int_rate"].notna()
            &
            (
                (self.df["loan_int_rate"] < 0)
                |
                (self.df["loan_int_rate"] > max_interest_rate)
            )
        ]

        self._log_validation_issues(
            invalid_df=invalid_interest,
            issue_name="invalid interest rate values",
            sample_columns=[
                "loan_int_rate",
                "loan_amnt",
                "person_income",
            ],
        )

    def _check_credit_history(self):
        invalid_credit_history = self.df[
            (self.df["cb_person_cred_hist_length"].notna())
            &
            (
                (self.df["cb_person_cred_hist_length"]<0)
                | 
                (self.df["cb_person_cred_hist_length"]>self.df["person_age"])
            )
        ]

        self._log_validation_issues(
            invalid_df = invalid_credit_history,
            issue_name = "invalid credit history length",
            sample_columns = ["person_age",
            "cb_person_cred_hist_length"]
        )

    def _check_loan_amount(self):
        min_loan_amount = self.params["validation"]["min_loan_amount"]

        invalid_loan_amount = self.df[
            self.df["loan_amnt"] < min_loan_amount
        ]

        self._log_validation_issues(
            invalid_df=invalid_loan_amount,
            issue_name="invalid loan amount",
            sample_columns=[
                "loan_amnt",
                "person_income",
                "loan_intent",
            ],
        )