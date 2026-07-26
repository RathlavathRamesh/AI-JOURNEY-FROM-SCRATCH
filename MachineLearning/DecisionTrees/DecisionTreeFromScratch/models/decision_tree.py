import numpy as np

from utils.build_tree import build_tree
from utils.predict_utils import predict


class DecisionTreeClassifier:

    def __init__(self):

        self.root = None

    def fit(self, X, y):

        self.root = build_tree(
            X,
            y
        )

    def predict(self, X):

        return predict(
            X,
            self.root
        )