import numpy as np

from utils.information_gain import information_gain

parent = np.array([0,0,1,1])

left = np.array([0,0])

right = np.array([1,1])

print(
    information_gain(
        parent,
        left,
        right
    )
)

parent = np.array([
    0,
    0,
    0,
    1
])
#0.813
left = np.array([
    0,
    0
])
#0
right = np.array([
    0,
    1
])
#1
print(
    information_gain(
        parent,
        left,
        right
    )
)