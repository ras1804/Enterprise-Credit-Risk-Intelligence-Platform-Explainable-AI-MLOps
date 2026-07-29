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

if __name__ == "__main__":
    main()