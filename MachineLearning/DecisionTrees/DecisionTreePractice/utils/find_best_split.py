import numpy as np

from utils.split import split_dataset
from utils.information_gain import information_gain


def find_best_split(X, y):

    n_features = X.shape[1]

    best_gain = -1
    best_feature = None
    best_threshold = None

    for feature_index in range(n_features):

        feature_values = X[:, feature_index]

        sorted_values = np.sort(
            np.unique(feature_values)
        )

        if len(sorted_values) < 2:
            continue

        thresholds = (
            sorted_values[:-1]
            +
            sorted_values[1:]
        ) / 2

        for threshold in thresholds:

            X_left, y_left, X_right, y_right = split_dataset(
                X,
                y,
                feature_index,
                threshold
            )

            gain = information_gain(
                y,
                y_left,
                y_right
            )

            if gain > best_gain:

                best_gain = gain
                best_feature = feature_index
                best_threshold = threshold

    return (
        best_feature,
        best_threshold,
        best_gain
    )