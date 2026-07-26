import numpy as np

from utils.model_io import load_model


model = load_model(
    "saved_models/decision_tree.pkl"
)

sample = np.array([[5.8, 2.7, 5.1, 1.9]])
prediction = model.predict(sample)
print("Prediction:", prediction[0])