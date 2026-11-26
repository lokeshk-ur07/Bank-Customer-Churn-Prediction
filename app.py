import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Bank Churn Intelligence", page_icon="🏦", layout="wide")
ROOT = Path(__file__).parent
MODEL = joblib.load(ROOT / "churn_model.pkl")
DATA_PATH = ROOT / "European_Bank.csv"

def make_features(frame):
    frame = frame.copy()
    frame["BalanceSalaryRatio"] = frame["Balance"] / (frame["EstimatedSalary"] + 1)
    frame["ProductDensity"] = frame["NumOfProducts"] / (frame["Tenure"] + 1)
    frame["EngagementProductInteraction"] = frame["IsActiveMember"] * frame["NumOfProducts"]
    frame["AgeTenureInteraction"] = frame["Age"] * frame["Tenure"]
    return frame

def risk_band(p):
    if p < 0.20: return "Low"
    if p < 0.50: return "Medium"
    return "High"

st.title("🏦 Bank Customer Churn Intelligence")
st.caption("Predictive risk scoring • Holdout-validated Random Forest • Decision support, not an automated customer decision")
tab1, tab2, tab3 = st.tabs(["Customer risk calculator", "Portfolio analytics", "What-if simulator"])

with tab1:
    st.subheader("Enter customer information")
    c1,c2,c3 = st.columns(3)
    with c1:
        credit = st.number_input("Credit score", 300, 850, 650)
        geography = st.selectbox("Geography", ["France","Germany","Spain"])
        gender = st.selectbox("Gender", ["Female","Male"])
        age = st.slider("Age", 18, 92, 40)
    with c2:
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Balance", min_value=0.0, value=75000.0, step=1000.0)
        products = st.selectbox("Number of products", [1,2,3,4], index=1)
        card = st.selectbox("Has credit card", [1,0], format_func=lambda x: "Yes" if x==1 else "No")
    with c3:
        active = st.selectbox("Active member", [1,0], format_func=lambda x: "Yes" if x==1 else "No")
        salary = st.number_input("Estimated salary", min_value=0.0, value=80000.0, step=1000.0)
        threshold = st.slider("Binary alert threshold", 0.05, 0.90, 0.50, 0.05)
    if st.button("Calculate churn risk", type="primary"):
        row = pd.DataFrame([{"CreditScore":credit,"Geography":geography,"Gender":gender,"Age":age,
          "Tenure":tenure,"Balance":balance,"NumOfProducts":products,"HasCrCard":card,
          "IsActiveMember":active,"EstimatedSalary":salary}])
        p=float(MODEL.predict_proba(make_features(row))[:,1][0])
        st.metric("Estimated churn probability", f"{p:.1%}")
        st.write(f"Risk band: **{risk_band(p)}**")
        st.write(f"Binary alert at selected threshold: **{'Flag for review' if p >= threshold else 'Below alert threshold'}**")
        st.progress(p)
        st.caption("Risk bands are illustrative operating categories. The alert threshold should be calibrated to campaign capacity and the cost of false positives/false negatives.")

with tab2:
    st.subheader("Portfolio overview")
    if DATA_PATH.exists():
        df=pd.read_csv(DATA_PATH)
        churn=float(df.Exited.mean())
        a,b,c=st.columns(3)
        a.metric("Customers",f"{len(df):,}")
        b.metric("Observed churn rate",f"{churn:.1%}")
        c.metric("Churned customers",f"{int(df.Exited.sum()):,}")
        left,right=st.columns(2)
        with left:
            st.write("Churn rate by geography")
            st.bar_chart(df.groupby("Geography").Exited.mean())
        with right:
            st.write("Churn rate by product count")
            st.bar_chart(df.groupby("NumOfProducts").Exited.mean())
        st.write("Churn rate by active-member status")
        st.bar_chart(df.groupby("IsActiveMember").Exited.mean())
        st.caption("These are descriptive associations in the supplied dataset, not causal effects.")
    else:
        st.warning("Place European_Bank.csv beside app.py to enable portfolio analytics.")

with tab3:
    st.subheader("Change customer inputs and compare predicted risk")
    base_age=st.slider("Scenario age",18,92,42,key="w_age")
    base_products=st.select_slider("Scenario product count",[1,2,3,4],value=1,key="w_products")
    base_active=st.selectbox("Scenario active status",["Inactive","Active"],key="w_active")
    base_balance=st.number_input("Scenario balance",min_value=0.0,value=90000.0,step=5000.0,key="w_balance")
    base_salary=st.number_input("Scenario estimated salary",min_value=0.0,value=90000.0,step=5000.0,key="w_salary")
    scenario=pd.DataFrame([{"CreditScore":650,"Geography":"France","Gender":"Female","Age":base_age,
      "Tenure":5,"Balance":base_balance,"NumOfProducts":base_products,"HasCrCard":1,
      "IsActiveMember":1 if base_active=="Active" else 0,"EstimatedSalary":base_salary}])
    p=float(MODEL.predict_proba(make_features(scenario))[:,1][0])
    st.metric("Scenario churn probability",f"{p:.1%}",delta=f"{risk_band(p)} risk")
    st.info("This simulator changes selected inputs while holding other fields constant. It illustrates model sensitivity, not the causal impact of an intervention.")

st.divider()
st.caption("Model: Random Forest, 400 trees. Holdout split: 80/20 stratified. Probability estimates are not guarantees. Validate locally and review fairness, calibration, privacy and governance before production use.")
