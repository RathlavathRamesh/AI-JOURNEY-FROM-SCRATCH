import numpy as np

from models.node import Node
from utils.find_best_split import find_best_split
from utils.split import split_dataset


def build_tree(X, y):

    # Stop if all labels are the same
    if len(np.unique(y)) == 1:
        return Node(value=y[0])

    feature, threshold, gain = find_best_split(X, y)

    # No useful split found
    if gain <= 0:

        values, counts = np.unique(y, return_counts=True)
        majority = values[np.argmax(counts)]

        return Node(value=majority)

    X_left, y_left, X_right, y_right = split_dataset(
        X,
        y,
        feature,
        threshold
    )

    left_child = build_tree(
        X_left,
        y_left
    )

    right_child = build_tree(
        X_right,
        y_right
    )

    return Node(
        feature=feature,
        threshold=threshold,
        left=left_child,
        right=right_child
    )