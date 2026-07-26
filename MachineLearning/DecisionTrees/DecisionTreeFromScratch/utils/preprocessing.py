import pandas as pd
import numpy as np
from sklearn.datasets import load_iris






def load_iris_dataset():

    iris = load_iris()
    X = iris.data

    y = iris.target

    return X, y