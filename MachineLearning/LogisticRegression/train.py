import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from model import LogisticRegressionScratch
import pickle



df = pd.read_csv("data/diabetes.csv")
print(df.head())

X = df.drop("Outcome", axis=1).values
y = df["Outcome"].values

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegressionScratch(
    learning_rate=0.01,
    epochs=1000

)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Predictions:", predictions)

accuracy = np.mean(predictions == y_test)
print("Accuracy:", accuracy)
model_data = {
    "weights": model.weights,
    "bias": model.bias,
    "loss_history": model.loss_history

}
with open("models/logistic_model.pkl", "wb") as file:
    pickle.dump(model_data, file)
print("Model Saved Successfully")