import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os

# Page config
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

# Load model, scaler
base_path = os.path.dirname(__file__)

with open(os.path.join(base_path, 'fraud_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(base_path, 'fraud_scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

# Title
st.title("💳 Credit Card Fraud Detection App")
st.write("Fill in the transaction details below to predict whether it is **Fraudulent** or **Legitimate**.")
st.markdown("---")

# Input fields
col1, col2 = st.columns(2)

with col1:
    transaction_amount = st.number_input("Transaction Amount ($)", min_value=1.0, max_value=5000.0, value=150.0)
    transaction_hour = st.number_input("Transaction Hour (0-23)", min_value=0, max_value=23, value=14)
    age = st.number_input("Cardholder Age", min_value=18, max_value=75, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    card_type = st.selectbox("Card Type", ["Visa", "MasterCard", "Amex", "Discover"])
    merchant_category = st.selectbox("Merchant Category", ["Retail", "Travel", "Food", "Online", "Entertainment"])

with col2:
    num_transactions_today = st.number_input("Transactions Today", min_value=1, max_value=15, value=3)
    account_age_days = st.number_input("Account Age (days)", min_value=1, max_value=3650, value=365)
    is_international = st.selectbox("International Transaction", ["No", "Yes"])
    is_new_device = st.selectbox("New Device Used", ["No", "Yes"])
    failed_pin_attempts = st.number_input("Failed PIN Attempts", min_value=0, max_value=5, value=0)
    distance_from_home = st.number_input("Distance From Home (km)", min_value=0.0, max_value=1000.0, value=10.0)

st.markdown("---")

# Encode inputs
gender_enc = 1 if gender == "Male" else 0
card_type_enc = {"Amex": 0, "Discover": 1, "MasterCard": 2, "Visa": 3}[card_type]
merchant_enc = {"Entertainment": 0, "Food": 1, "Online": 2, "Retail": 3, "Travel": 4}[merchant_category]
is_international_enc = 1 if is_international == "Yes" else 0
is_new_device_enc = 1 if is_new_device == "Yes" else 0

input_data = np.array([[transaction_amount, transaction_hour, age, gender_enc,
                        card_type_enc, merchant_enc, num_transactions_today,
                        account_age_days, is_international_enc, is_new_device_enc,
                        failed_pin_attempts, distance_from_home]])

# Predict button
if st.button("🔍 Detect Fraud"):
    scaled_input = scaler.transform(input_data)
    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0]

    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ **This transaction is likely FRAUDULENT!**")
        st.metric("Fraud Probability", f"{probability[1]*100:.1f}%")
        st.markdown("### 🚨 Recommended Actions:")
        st.write("- Immediately block the transaction")
        st.write("- Notify the cardholder via SMS/email alert")
        st.write("- Temporarily freeze the card for security")
        st.write("- Escalate to the fraud investigation team")
    else:
        st.success(f"✅ **This transaction appears LEGITIMATE!**")
        st.metric("Legitimate Probability", f"{probability[0]*100:.1f}%")
        st.markdown("### 🌟 Transaction Looks Safe:")
        st.write("- Approve the transaction")
        st.write("- Continue standard monitoring")
        st.write("- No action required at this time")

    # Show probability bar
    st.markdown("---")
    st.markdown("### 📊 Prediction Probabilities")
    prob_df = pd.DataFrame({
        'Outcome': ['Legitimate', 'Fraud'],
        'Probability': [probability[0], probability[1]]
    })
    st.bar_chart(prob_df.set_index('Outcome'))
