import numpy as np


def entropy(y):
    """
    Calculate Shannon Entropy.

    Parameters
    ----------
    y : numpy array
        Array containing class labels.

    Returns
    -------
    float
        Entropy of the labels.
    """

    # Empty dataset has no uncertainty
    if len(y) == 0:
        return 0

    # Count occurrences of every class
    unique_classes, counts = np.unique(y, return_counts=True)

    # Convert counts to probabilities
    probabilities = counts / len(y)

    # Calculate entropy
    entropy = 0

    for p in probabilities:

        # avoid log(0)
        if p > 0:
            entropy -= p * np.log2(p)

    return entropy