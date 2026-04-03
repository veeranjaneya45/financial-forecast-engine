import pandas as pd


def load_data(file_path):
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def create_features(df):
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df