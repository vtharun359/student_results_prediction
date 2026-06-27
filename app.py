import pickle
import numpy as np
import pandas as pd
import streamlit as st
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
st.set_page_config(page_title="Student Result Prediction")
st.title("🎓 Student Result Prediction System")
st.write("Predict whether a student will PASS or FAIL")
st.header("Enter Student Details")
hours = st.slider("Study Hours Per Day", 1, 12, 6)
attendance = st.slider("Attendance Percentage", 40, 100, 75)
marks = st.slider("Previous Exam Marks", 30, 100, 60)
assignments = st.slider("Assignments Completed", 0, 10, 5)
sleep = st.slider("Sleep Hours Per Day", 4, 10, 7)
if st.button("Predict Result"):
    input_data = np.array([hours, attendance, marks, assignments, sleep]).reshape(1, -1)
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]
    confidence = probability[prediction] * 100
    st.subheader("Prediction Result")
    if prediction == 1:
        st.success("PASS")
    else:
        st.error("FAIL")
    st.info(f"Confidence Score: {confidence:.2f}%")
    st.subheader("Input Summary")
    table = pd.DataFrame({
        "Feature": ["Study Hours", "Attendance", "Previous Marks", "Assignments", "Sleep Hours"],
        "Value": [hours, attendance, marks, assignments, sleep]
    })
    st.table(table)
