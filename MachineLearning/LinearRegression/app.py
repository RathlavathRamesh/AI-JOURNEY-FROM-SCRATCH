import streamlit as st

from predict import predict_marks

st.title("Student Marks Prediction")

hours = st.number_input("Hours Studied",0.0)
print(f"Hours Studied : {hours}")
if st.button("Predict"):

    marks = predict_marks(hours)
    print(f"Predicted Marks : {marks:.2f}")
    st.success(f"Predicted Marks : {marks:.2f}")