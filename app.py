import streamlit as st
import numpy as np
import pickle

# Load model & scaler
model = pickle.load(open("loan_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page config
st.set_page_config(page_title="Loan Prediction System", layout="wide")

# CSS Styling
st.markdown("""
<style>
.title {
    text-align: center;
    color: white;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    color: black;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
    margin-bottom: 20px;
}
.result-card {
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    color: white;
}
.green {
    background-color: #28a745;
}
.red {
    background-color: #dc3545;
}
.info-box {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    margin: 5px 0;
    box-shadow: 0px 2px 6px rgba(0,0,0,0.2);
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 class='title'>🏦 Loan Approval Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<h4 class='title'>AI Powered Loan Decision Tool</h4>", unsafe_allow_html=True)

# Input Section
st.markdown("## 📋 Applicant Details")

col1, col2 = st.columns(2)

with col1:
    dependents = st.number_input("Number of Dependents", 0)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_emp = st.selectbox("Self Employed", ["Yes", "No"])
    income = st.number_input("Annual Income")

with col2:
    loan_amount = st.number_input("Loan Amount")
    loan_term = st.number_input("Loan Term")
    cibil = st.number_input("CIBIL Score")
    bank_assets = st.number_input("Bank Assets Value")

res_assets = st.number_input("Residential Assets Value")
com_assets = st.number_input("Commercial Assets Value")
lux_assets = st.number_input("Luxury Assets Value")

# Convert categorical
education = 1 if education == "Graduate" else 0
self_emp = 1 if self_emp == "Yes" else 0

# Predict Button
if st.button("🔍 Predict Loan Status"):

    data = np.array([[ 
        0,
        dependents,
        education,
        self_emp,
        income,
        loan_amount,
        loan_term,
        cibil,
        res_assets,
        com_assets,
        lux_assets,
        bank_assets
    ]])

    data = scaler.transform(data)

    prediction = model.predict(data)
    prob = model.predict_proba(data)

    st.markdown("## 📊 Prediction Result")

    col1, col2 = st.columns(2)

    # Result box
    with col1:
        if prediction[0] == 1:
            st.markdown(f"""
            <div class="result-card green">
                <h2>✅ Loan Approved</h2>
                <h1>{prob[0][1]*100:.2f}%</h1>
                <p>Approval Probability</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card red">
                <h2>❌ Loan Rejected</h2>
                <h1>{prob[0][0]*100:.2f}%</h1>
                <p>Rejection Probability</p>
            </div>
            """, unsafe_allow_html=True)

    # Rejection rate
    with col2:
        st.markdown(f"""
        <div class="result-card red">
            <h2>⚠️ Risk Level</h2>
            <h1>{prob[0][0]*100:.2f}%</h1>
        </div>
        """, unsafe_allow_html=True)

    # =============================
    # 🧠 DETAILED ANALYSIS SECTION
    # =============================

    st.markdown("## 🧠 Detailed Decision Analysis")

    reasons = []
    good_points = []
    suggestions = []

    # ❌ Negative factors
    if cibil < 600:
        reasons.append("Low Credit Score (Below 600)")
        suggestions.append("Improve your CIBIL score above 700")

    if income < 300000:
        reasons.append("Low Annual Income")
        suggestions.append("Increase income or apply for smaller loan")

    if loan_amount > income:
        reasons.append("Loan Amount exceeds income level")
        suggestions.append("Reduce loan amount")

    if res_assets + com_assets + lux_assets + bank_assets < loan_amount:
        reasons.append("Insufficient asset backing")
        suggestions.append("Provide more assets or collateral")

    # ✅ Positive factors
    if cibil >= 700:
        good_points.append("Excellent Credit Score")

    if income >= 500000:
        good_points.append("Strong Income Level")

    if loan_amount < income:
        good_points.append("Affordable Loan Amount")

    if res_assets + com_assets + lux_assets + bank_assets > loan_amount:
        good_points.append("Strong Asset Support")

    # =============================
    # 🎯 DISPLAY BASED ON RESULT
    # =============================

    if prediction[0] == 1:
        st.markdown("### ✅ Why Loan Was Approved")

        for g in good_points:
            st.success(f"✔ {g}")

        if len(good_points) == 0:
            st.info("Applicant meets basic approval criteria")

    else:
        st.markdown("### ❌ Why Loan Was Rejected")

        for r in reasons:
            st.error(f"✖ {r}")

        st.markdown("### 💡 How to Improve")

        for s in suggestions:
            st.warning(f"👉 {s}")