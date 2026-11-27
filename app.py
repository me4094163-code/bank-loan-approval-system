import streamlit as st
import requests

st.set_page_config(page_title="Bank Loan Approval", page_icon="🏦", layout="centered")

st.title("🏦 Bank Loan Approval System")
st.markdown("Loan approval prediction using **Ensemble Learning (Voting Classifier)** and **FastAPI**.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Applicant Information")
    person_age = st.number_input("Age", min_value=18, max_value=100, value=28)
    person_income = st.number_input("Annual Income ($)", min_value=1000, max_value=5000000, value=60000, step=1000)
    person_emp_length = st.number_input("Employment Length (Years)", min_value=0.0, max_value=60.0, value=4.0, step=0.5)
    person_home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])
    cb_person_default_on_file = st.selectbox("Historical Default", ["N", "Y"])
    cb_person_cred_hist_length = st.number_input("Credit History Length (Years)", min_value=0, max_value=50, value=5)

with col2:
    st.subheader("Loan Details")
    loan_amnt = st.number_input("Loan Amount ($)", min_value=500, max_value=100000, value=10000, step=500)
    loan_int_rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=35.0, value=11.0, step=0.1)
    loan_intent = st.selectbox(
        "Loan Intent",
        ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    )
    loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
    auto_percent = round(min(loan_amnt / person_income, 1.0), 2)
    loan_percent_income = st.slider(
        "Loan Percent of Income",
        min_value=0.0, max_value=1.0, value=auto_percent, step=0.01
    )

st.divider()

if st.button("Predict Loan Approval", use_container_width=True, type="primary"):
    payload = {
        "person_age": int(person_age),
        "person_income": int(person_income),
        "person_home_ownership": person_home_ownership,
        "person_emp_length": float(person_emp_length),
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": int(loan_amnt),
        "loan_int_rate": float(loan_int_rate),
        "loan_percent_income": float(loan_percent_income),
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": int(cb_person_cred_hist_length)
    }

    try:
        with st.spinner("Analyzing application..."):
            response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)

        if response.status_code == 200:
            result = response.json()
            prob = result["approval_probability"]

            if result["prediction"] == 1:
                st.success(f"Approved — Confidence: {prob}%")
            else:
                st.error(f"Rejected — Default Risk: {result['rejection_probability']}%")

            st.progress(int(prob), text=f"Approval Probability: {prob}%")
        else:
            st.warning(f"API Error: {response.text}")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Make sure the API server is running on port 8000.")