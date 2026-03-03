import pandas as pd

def load_and_preprocess_data(path):
    df = pd.read_csv(path)

    # Fill missing values
    df = df.fillna(df.median(numeric_only=True))

    # Convert categorical columns
    df = pd.get_dummies(df, drop_first=True)

    return df