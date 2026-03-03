from src.model_training import train_model
from src.evaluation import evaluate_model
from src.feature_engineering import feature_engineering
import pandas as pd


def main():
    print("Loading data...")
    df = pd.read_csv("data/raw/student_performance.csv")

    print("Applying feature engineering...")
    df = feature_engineering(df)

    print("Training model...")
    model, X_test, y_test = train_model(df)

    print("Evaluating model...")
    r2, mae, mse, rmse = evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()