import pandas as pd
import src.utils.logger
from src.data.data_ingestion import DataIngestion
from src.utils.config import load_params
from src.data.data_validation import DataValidation
from src.features.feature_engineering import FeatureEngineering
from sklearn.model_selection import train_test_split

def main():

    params = load_params()

    ingestion = DataIngestion(params)
    df = ingestion.run()

    validator = DataValidation(df, params)
    df = validator.run()

    feature_engineering = FeatureEngineering(params)

    df = feature_engineering.remove_duplicates(df)

    df = feature_engineering.remove_invalid_records(df)

    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["training"]["test_size"],
        random_state=params["training"]["random_state"],
        stratify=y,
    )

    X_train = feature_engineering.fit_transform(X_train)

    X_test = feature_engineering.transform(X_test)

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print(
    feature_engineering.preprocessor
    .get_feature_names_out()
    )

    print("\nFeature names:")
    print(X_train.columns.tolist())

    print("\nTraining missing values:")
    print(X_train.isnull().sum().sum())

    print("\nTesting missing values:")
    print(X_test.isnull().sum().sum())

    print("\nTraining data types:")
    print(X_train.dtypes.value_counts())

    print("\nTarget distribution:")
    print(y.value_counts())

    print("\nTarget percentage:")
    print(y.value_counts(normalize=True) * 100)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))

if __name__ == "__main__":
    main()