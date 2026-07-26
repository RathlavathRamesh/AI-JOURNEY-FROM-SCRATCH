import numpy as np
from utils.split import split_dataset


X = np.array([
    [22,25000],
    [25,35000],
    [28,45000],
    [35,55000],
    [40,65000]
])

y = np.array([0,0,1,1,1])

X_left, y_left, X_right, y_right = split_dataset(
    X,
    y,
    feature_index=0,
    threshold=30
)

print("Left Features")
print(X_left)

print()

print("Left Labels")
print(y_left)

print()

print("Right Features")
print(X_right)

print()

print("Right Labels")
print(y_right)