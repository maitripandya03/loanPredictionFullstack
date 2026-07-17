import streamlit as st
import requests

st.title("Loan Approval Prediction System")


# User Inputs
no_of_dependents = st.number_input(" no_of_dependents", min_value=0)

income_annum = st.number_input(" income_annum")

loan_amount = st.number_input(" loan_amount")

loan_term = st.number_input(" loan_term")

cibil_score = st.number_input(" cibil_score", min_value=0, max_value=900)

total_assets_values=st.number_input("total_assets_values")


# Predict Button
if st.button("Predict Loan Status"):

    payload = {
        'no_of_dependents': no_of_dependents,
        'income_annum': income_annum,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'cibil_score': cibil_score,
        'total_assets_values':total_assets_values,
    }

    # API Call
    response = requests.post("http://127.0.0.1:8000/predict", json=payload)

    result = response.json()

    st.subheader(f"Prediction: {result['prediction']}")

    st.write(f"Approval Probability: {result['approval_probability']}")
