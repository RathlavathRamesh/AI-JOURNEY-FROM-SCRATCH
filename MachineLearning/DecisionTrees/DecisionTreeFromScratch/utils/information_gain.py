from utils.entropy import entropy


def information_gain(parent_y,
                     left_y,
                     right_y):
    
    if len(left_y) == 0 or len(right_y) == 0:
        return 0


    parent_entropy = entropy(parent_y)

    left_entropy = entropy(left_y)

    right_entropy = entropy(right_y)

    n = len(parent_y)

    n_left = len(left_y)

    n_right = len(right_y)

    weighted_entropy = (
        (n_left / n) * left_entropy
        +
        (n_right / n) * right_entropy
    )

    gain = parent_entropy - weighted_entropy

    return gain