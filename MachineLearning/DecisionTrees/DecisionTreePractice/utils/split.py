import numpy as np


def split_dataset(X, y, feature_index, threshold):

    feature_values = X[:, feature_index]

    left_mask = feature_values <= threshold
    right_mask = feature_values > threshold

    X_left = X[left_mask]
    y_left = y[left_mask]

    X_right = X[right_mask]
    y_right = y[right_mask]

    return X_left, y_left, X_right, y_right