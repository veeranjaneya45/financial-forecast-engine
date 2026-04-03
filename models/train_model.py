import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

from utils.preprocess import load_data, create_features


# Load dataset
df = load_data("data/financial_data.csv")

# Create ML features
df = create_features(df)

# Features
X = df[["month", "year"]]

# Target
y = df["revenue"]

# Train model
model = LinearRegression()

model.fit(X, y)

# Save model
pickle.dump(model, open("models/forecast_model.pkl", "wb"))

print("Model trained successfully!")