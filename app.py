import streamlit as st
import numpy as np
import joblib

model = joblib.load("house_poly_model.pkl")
poly = joblib.load("house_poly_transform.pkl")

st.title("House Price Prediction")

size = st.number_input("House Size (sqft)", min_value=0)

if st.button("Predict Price"):

    data = np.array([[size]])

    data_poly = poly.transform(data)

    prediction = model.predict(data_poly)

    st.success(f"Estimated Price: {prediction[0]:.2f} thousand dollars")