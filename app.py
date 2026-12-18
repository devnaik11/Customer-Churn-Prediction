import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/churn_model.pkl")

st.title("Customer Churn Prediction")
st.write("Predict Whether a customer will leave or remain active.")

age = st.number_input(
    "Customer Age",min_value=18,max_value=100,value=25
)

subscription_type = st.selectbox(
    "Subscription Type",
    ["Basic", "Standard", "Premium"]
)

usage_hours = st.number_input(
    "Usage Hours", min_value=0.0,max_value=200.0, value=10.0
)

payment_history = st.selectbox(
    "Payment History",
    ["Good", "Failed", "Late"]
)

login_frequency = st.number_input(
    "Login Frequency",
    min_value=0,max_value=100,value=20
)

if st.button("Predict Churn"):

    customer = pd.DataFrame([{
        "age": age,
        "subscription_type": subscription_type,
        "usage_hours": usage_hours,
        "payment_history": payment_history,
        "login_frequency": login_frequency
    }])

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    if prediction == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to remain active...")

    st.write(f"Churn Probability: {probability*100:.2f} %" )