import numpy as np


def predict_sample(sample, node):
    """
    Predict the class label for a single sample by traversing
    the decision tree.

    Parameters
    ----------
    sample : np.ndarray
        A single input sample.
        Example:
        [5.1, 3.5, 1.4, 0.2]

    node : Node
        Current node of the decision tree.

    Returns
    -------
    int
        Predicted class label.
    """

    # Base Case:
    # If we've reached a leaf node,
    # return its stored class.
    if node.value is not None:
        return node.value

    # Decide which branch to follow.
    if sample[node.feature] <= node.threshold:
        return predict_sample(sample, node.left)

    return predict_sample(sample, node.right)


def predict(X, root):
    """
    Predict class labels for multiple samples.

    Parameters
    ----------
    X : np.ndarray
        Dataset of shape (n_samples, n_features)

    root : Node
        Root node of the trained tree.

    Returns
    -------
    np.ndarray
        Predicted labels.
    """

    predictions = []

    for sample in X:
        prediction = predict_sample(sample, root)
        predictions.append(prediction)

    return np.array(predictions)