import numpy as np
from entropy import entropy

# Example 1
y1 = np.array([1, 1, 1, 1])

print("Entropy 1:", entropy(y1))

# Example 2
y2 = np.array([0, 0, 1, 1])

print("Entropy 2:", entropy(y2))

# Example 3
y3 = np.array([0, 0, 0, 1])

print("Entropy 3:", entropy(y3))