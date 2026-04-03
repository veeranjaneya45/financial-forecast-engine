import streamlit as st
import pickle
import pandas as pd


# Load model
model = pickle.load(open("models/forecast_model.pkl", "rb"))

st.title("📈 Financial Forecast Engine")

st.write("Predict future revenue using machine learning")


month = st.slider("Select Month", 1, 12)

year = st.number_input("Enter Year", 2024, 2035)


if st.button("Predict Revenue"):

    data = pd.DataFrame([[month, year]], columns=["month", "year"])

    prediction = model.predict(data)[0]

    st.success(f"Predicted Revenue: {prediction}")