import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load():
    return joblib.load("model.pkl")

bundle = load()
model, cols = bundle["model"], bundle["columns"]

st.title("Airline Passenger Satisfaction Predictor")
st.write("Enter passenger and flight details to predict satisfaction.")

c1, c2 = st.columns(2)
with c1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    cust = st.selectbox("Customer Type", ["Loyal Customer", "disloyal Customer"])
    age = st.slider("Age", 7, 85, 35)
    travel = st.selectbox("Type of Travel", ["Business travel", "Personal Travel"])
    cls = st.selectbox("Class", ["Business", "Eco", "Eco Plus"])
    dist = st.number_input("Flight Distance", 30, 5000, 1000)
    dep = st.number_input("Departure Delay (minutes)", 0, 1600, 0)
    arr = st.number_input("Arrival Delay (minutes)", 0, 1600, 0)
with c2:
    names = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
             "Gate location", "Food and drink", "Online boarding", "Seat comfort",
             "Inflight entertainment", "On-board service", "Leg room service",
             "Baggage handling", "Checkin service", "Inflight service", "Cleanliness"]
    ratings = {n: st.slider(n, 0, 5, 3) for n in names}

row = {"Gender": ["Female", "Male"].index(gender),
       "Customer Type": ["Loyal Customer", "disloyal Customer"].index(cust),
       "Age": age,
       "Type of Travel": ["Business travel", "Personal Travel"].index(travel),
       "Class": ["Business", "Eco", "Eco Plus"].index(cls),
       "Flight Distance": dist,
       "Departure Delay in Minutes": dep,
       "Arrival Delay in Minutes": arr, **ratings}

if st.button("Predict"):
    X_new = pd.DataFrame([row])[cols]
    prob = model.predict_proba(X_new)[0, 1]
    if prob >= 0.5:
        st.success(f"Predicted: SATISFIED (probability {prob:.1%})")
    else:
        st.error(f"Predicted: NEUTRAL OR DISSATISFIED (satisfied probability {prob:.1%})")