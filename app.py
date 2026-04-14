import streamlit as st
import pandas as pd
import pickle

# Load model
data = pickle.load(open("car_price_model.pkl", "rb"))
model = data["model"]
columns = data["columns"]

st.title("🚗 Car Price Prediction App")

st.write("Enter car details to predict price")

# User inputs
year = st.number_input("Year", min_value=2000, max_value=2025, step=1)
present_price = st.number_input("Present Price (in lakhs)", step=0.1)
kms_driven = st.number_input("Kilometers Driven", step=100)
owner = st.selectbox("Owner", [0, 1, 2, 3])

fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

# Convert input to dataframe
input_dict = {
    "Year": year,
    "Present_Price": present_price,
    "Kms_Driven": kms_driven,
    "Owner": owner,
    "Fuel_Type_Diesel": 1 if fuel_type == "Diesel" else 0,
    "Fuel_Type_Petrol": 1 if fuel_type == "Petrol" else 0,
    "Seller_Type_Individual": 1 if seller_type == "Individual" else 0,
    "Transmission_Manual": 1 if transmission == "Manual" else 0
}

input_df = pd.DataFrame([input_dict])

# Align columns
input_df = input_df.reindex(columns=columns, fill_value=0)

# Prediction
if st.button("Predict Price"):
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Selling Price: ₹ {round(prediction, 2)} Lakhs")