import numpy as np
from typing import List


class LogisticRegressionScratch:
    """
    Logistic Regression implemented from scratch using NumPy.
    """

    def __init__(self, learning_rate: float = 0.01, epochs: int = 1000):

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0.0

        self.loss_history = []

    # -------------------------------------------------------
    # Numerically Stable Sigmoid
    # -------------------------------------------------------

    def sigmoid(self, z):
        return np.where(
            z >= 0,
            1 / (1 + np.exp(-z)),
            np.exp(z) / (1 + np.exp(z))
        )

    # -------------------------------------------------------
    # Binary Cross Entropy Loss
    # -------------------------------------------------------

    def compute_loss(self, y_true, y_pred):

        epsilon = 1e-9

        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        loss = -np.mean(

            y_true * np.log(y_pred)

            +

            (1 - y_true) * np.log(1 - y_pred)

        )

        return loss

    # -------------------------------------------------------
    # Training
    # -------------------------------------------------------

    def fit(self, X, y):

        samples, features = X.shape


        self.weights = np.zeros(features)

        self.bias = 0

        for epoch in range(self.epochs):

            z = np.dot(X, self.weights) + self.bias
            predictions = self.sigmoid(z)

            loss = self.compute_loss(y, predictions)

            self.loss_history.append(loss)

            dw = (1 / samples) * np.dot(X.T, (predictions - y))

            db = (1 / samples) * np.sum(predictions - y)

            self.weights -= self.learning_rate * dw

            self.bias -= self.learning_rate * db

            if epoch % 100 == 0:

                print(f"Epoch {epoch:4d}  Loss : {loss:.6f}")
    # -------------------------------------------------------
    # Probability Prediction
    # -------------------------------------------------------

    def predict_proba(self, X):

        z = np.dot(X, self.weights) + self.bias

        return self.sigmoid(z)

    # -------------------------------------------------------
    # Class Prediction
    # -------------------------------------------------------

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return np.where(probabilities >= 0.5, 1, 0)