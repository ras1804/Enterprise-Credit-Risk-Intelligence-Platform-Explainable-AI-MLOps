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

    def run(self):
        logger.info("Starting data validation")

        self._check_empty()
        self._check_columns()
        self._check_duplicates()
        self._check_missing_values()
        self._check_age()
        self._check_income()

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
        missing_values = self.df.isnull().sum()
        missing_values = missing_values[missing_values > 0]
        missing_values = missing_values.to_frame()
        missing_values['missing_percent'] = (missing_values/len(self.df))*100
        missing_values.rename(columns = {0:"missing_count"}, inplace=True)
        if not missing_values.empty:
            logger.warning(
                f"Missing values detected:\n{missing_values}"
            )

    def _check_age(self):
        invalid_age = self.df[
            (self.df["person_age"]<self.min_age)
            | (self.df["person_age"]>self.max_age)
        ]

        if not invalid_age.empty:
            logger.warning(
                f"Found {len(invalid_age)} records with invalid age values"
            )
            logger.warning(
                "sample invalid records:\n%s",
               invalid_age
               [    
                   [
                       "person_age",
                        "person_income",
                        "loan_amnt"
                    ]
               ].head()
            )
           
    def _check_income(self):
        invalid_income = self.df[
            self.df["person_income"]<self.min_income
        ]

        if not invalid_income.empty:
            logger.warning(
                f"Found {len(invalid_income)} records with negative income values"
            )

            logger.warning(
                "sample invalid income records:\n%s",
                invalid_income[
                    [
                        "person_age",
                        "person_income",
                        "loan_amnt"
                    ]
                ].head()
            )