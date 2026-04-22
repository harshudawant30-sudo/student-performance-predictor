import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.title("🎓 Student Performance Predictor")

# Inputs
hours = st.number_input("Study Hours", min_value=0.0)
attendance = st.number_input("Attendance (%)", min_value=0.0)
previous_score = st.number_input("Previous Score", min_value=0.0)

# Prediction
if st.button("Predict"):
    input_data = np.array([[hours, attendance, previous_score]])
    prediction = model.predict(input_data)
    
    st.success(f"Predicted Final Score: {prediction[0]:.2f}")