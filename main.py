import src.utils.logger
from src.data.data_ingestion import DataIngestion
from src.utils.config import load_params
from src.data.data_validation import DataValidation

def main():
    params = load_params()

    ingestion = DataIngestion(params)
    df = ingestion.run()

    validator = DataValidation(df, params)
    df = validator.run()

    print(df.head())
    # print(f"\nDatatset's shape: {df.shape}")
    # print(df["loan_int_rate"].describe())
    # print(df["cb_person_cred_hist_length"].describe())
    # print(df.sample(10))

if __name__ == "__main__":
    main()