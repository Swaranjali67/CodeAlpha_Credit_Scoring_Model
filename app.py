
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="🏦",
    layout="centered"
)

# Load Saved Model and Scaler
model = joblib.load("credit_model.pkl")
scaler = joblib.load("scaler.pkl")

# Application Title
st.title("🏦 Credit Scoring System")

st.write(
    "Enter applicant details below to predict loan approval status."
)

st.divider()

# Applicant Details
st.subheader("Applicant Information")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=25
)

income = st.number_input(
    "Annual Income (₹)",
    min_value=0,
    value=300000
)

loan_amount = st.number_input(
    "Loan Amount (₹)",
    min_value=0,
    value=100000
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=700
)

existing_debt = st.number_input(
    "Existing Debt (₹)",
    min_value=0,
    value=50000
)

payment_history = st.selectbox(
    "Payment History",
    options=[1, 0],
    format_func=lambda x: "Good" if x == 1 else "Poor"
)

st.divider()

# Prediction Button
if st.button("Predict Loan Status", use_container_width=True):

    # Prepare Input Data
    input_data = pd.DataFrame(
        [[
            age,
            income,
            loan_amount,
            credit_score,
            existing_debt,
            payment_history
        ]],
        columns=[
            "Age",
            "Income",
            "Loan_Amount",
            "Credit_Score",
            "Existing_Debt",
            "Payment_History"
        ]
    )

    # Apply Same Scaling
    input_scaled = scaler.transform(input_data)

    # Predict Loan Status
    prediction = model.predict(input_scaled)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Rejected ❌")

    st.caption(
        "This is an educational ML prediction, not an actual lending decision."
    )
