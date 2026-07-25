import streamlit as st
import numpy as np
import pickle

from model import LogisticRegressionScratch

st.title("Diabetes Prediction System")

with open("models/logistic_model.pkl", "rb") as f:

    saved = pickle.load(f)

model = LogisticRegressionScratch()

model.weights = saved["weights"]

model.bias = saved["bias"]

preg = st.number_input("Pregnancies", 0)

glucose = st.number_input("Glucose", 0)

bp = st.number_input("Blood Pressure", 0)

skin = st.number_input("Skin Thickness", 0)

insulin = st.number_input("Insulin", 0)

bmi = st.number_input("BMI", 0.0)

pedigree = st.number_input("Diabetes Pedigree Function", 0.0)

age = st.number_input("Age", 1)

if st.button("Predict"):

    sample = np.array([[

        preg,

        glucose,

        bp,

        skin,

        insulin,

        bmi,

        pedigree,

        age

    ]])

    probability = model.predict_proba(sample)[0]

    prediction = model.predict(sample)[0]

    st.subheader(f"Probability : {probability:.4f}")

    if prediction == 1:

        st.error("Diabetic")

    else:

        st.success("Not Diabetic")