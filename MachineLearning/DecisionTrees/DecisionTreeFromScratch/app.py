import streamlit as st
import numpy as np

from utils.model_io import load_model
from utils.tree_plot import visualize_tree


# ------------------------
# Load Model
# ------------------------

model = load_model(
    "saved_models/decision_tree.pkl"
)

graph = visualize_tree(model.root)

st.graphviz_chart(graph.source)

st.title("Decision Tree Classifier")

st.write(
    "Predict Iris Flower Species"
)

st.divider()

# ------------------------
# Inputs
# ------------------------

sepal_length = st.number_input(
    "Sepal Length",
    value=5.0
)

sepal_width = st.number_input(
    "Sepal Width",
    value=3.0
)

petal_length = st.number_input(
    "Petal Length",
    value=4.0
)

petal_width = st.number_input(
    "Petal Width",
    value=1.0
)

# ------------------------

if st.button("Predict"):

    sample = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    prediction = model.predict(sample)

    class_names = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    st.success(
        f"Prediction : {class_names[prediction[0]]}"
    )
    
  