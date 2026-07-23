import pandas as pd
import numpy as np
import json

#read the data from the CSV file
data=pd.read_csv('data/student_scores.csv')

#print the first 5 rows of the data
print(data.head())

#read the input features and target variable
x=data["Hours"].values
y=data["Marks"].values
print(x)
print(y)

def predict(x, w, b):
    return w * x + b

print(predict(5,2,10))


def compute_cost(x, y, w, b):
    n = len(x)
    total_cost = 0
    for i in range(n):
        predicted_output=predict(x[i], w, b)
        error=predicted_output-y[i]
        squared_error=error**2
        total_cost += squared_error
        
    return total_cost/n

print(compute_cost(x,y,0,0))

learning_rate = 0.01

epochs = 1000

n = len(x)
w = 0
b = 0
for epoch in range(epochs):
    dw = 0
    db = 0
    for i in range(n):
        prediction = predict(x[i], w, b)
        error = prediction - y[i]
        dw += error * x[i]
        db += error
    dw = (2/n)*dw
    db = (2/n)*db
    w = w - learning_rate*dw
    b = b - learning_rate*db
    #every 100 epochs, print the cost
    if epoch % 100 == 0:
        print(epoch, compute_cost(x, y, w, b))

print(w,b)

#saving the model parameters to a JSON file
model = {
    "w": float(w),
    "b": float(b)
}

with open("models/weights.json", "w") as file:
    json.dump(model, file, indent=4)



