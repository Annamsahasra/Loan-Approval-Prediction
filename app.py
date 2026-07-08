import streamlit as st
import pandas as pd
import pickle

# ----------------------------
# Load Model and Preprocessor
# ----------------------------
model = pickle.load(open("loan_model.pkl", "rb"))
preprocessor = pickle.load(open("preprocessor.pkl", "rb"))

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Approval Prediction")
st.write("Predict whether a loan application will be Approved or Rejected.")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:

    no_of_dependents = st.selectbox(
        "Number of Dependents",
        [0, 1, 2, 3, 4, 5]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    income_annum = st.number_input(
        "Annual Income",
        min_value=0,
        value=5000000
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0,
        value=1000000
    )

    loan_term = st.slider(
        "Loan Term (Years)",
        1,
        20,
        10
    )

with col2:

    cibil_score = st.slider(
        "CIBIL Score",
        300,
        900,
        750
    )

    residential_assets_value = st.number_input(
        "Residential Asset Value",
        min_value=0,
        value=5000000
    )

    commercial_assets_value = st.number_input(
        "Commercial Asset Value",
        min_value=0,
        value=2000000
    )

    luxury_assets_value = st.number_input(
        "Luxury Asset Value",
        min_value=0,
        value=3000000
    )

    bank_asset_value = st.number_input(
        "Bank Asset Value",
        min_value=0,
        value=1000000
    )

st.markdown("---")

if st.button("Predict Loan Status"):

    input_df = pd.DataFrame({
        "no_of_dependents": [no_of_dependents],
        "education": [education],
        "self_employed": [self_employed],
        "income_annum": [income_annum],
        "loan_amount": [loan_amount],
        "loan_term": [loan_term],
        "cibil_score": [cibil_score],
        "residential_assets_value": [residential_assets_value],
        "commercial_assets_value": [commercial_assets_value],
        "luxury_assets_value": [luxury_assets_value],
        "bank_asset_value": [bank_asset_value]
    })

    input_processed = preprocessor.transform(input_df)

    prediction = model.predict(input_processed)[0]

    # Change this if your model uses opposite encoding
    if prediction == 0:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    # Show probability if available
    try:
        probs = model.predict_proba(input_processed)[0]

        st.subheader("Prediction Probability")

        st.write(f"Class 0 : {probs[0]*100:.2f}%")
        st.write(f"Class 1 : {probs[1]*100:.2f}%")

    except:
        pass