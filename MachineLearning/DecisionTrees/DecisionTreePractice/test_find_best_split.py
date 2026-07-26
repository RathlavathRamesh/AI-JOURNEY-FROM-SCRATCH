import numpy as np

from utils.find_best_split import find_best_split

X = np.array([
    [22,25000],
    [25,30000],
    [28,45000],
    [35,55000],
    [40,65000]
])

y = np.array([
    0,
    0,
    1,
    1,
    1
])

feature, threshold, gain = find_best_split(X, y)

print("Feature :", feature)
print("Threshold :", threshold)
print("Gain :", gain)