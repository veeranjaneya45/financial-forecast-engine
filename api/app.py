from fastapi import FastAPI
import pandas as pd
import pickle


app = FastAPI()

# Load trained model
model = pickle.load(open("models/forecast_model.pkl", "rb"))


@app.get("/")
def home():

    return {"message": "Financial Forecast Engine Running"}


@app.get("/predict")
def predict(month: int, year: int):

    data = pd.DataFrame([[month, year]], columns=["month", "year"])

    prediction = model.predict(data)[0]

    return {
        "month": month,
        "year": year,
        "predicted_revenue": float(prediction)
    }