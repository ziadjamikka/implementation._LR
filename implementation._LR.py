# Y^ = b1X + B0 + e
""""
Y^ -> Predicted Value
b1 -> Coefficient of X (also called slope)
x -> Independent Variable
B0 -> Intercept (value of Y when X=0)
e -> Error Term
"""

# Make implementation for linear regression algorithm by 3 ways ( simple, absolute, square )

# Simple Error (Sum of Errors)
"""
S(E) = Σ (Yi - Y^i)
"""

import numpy as np

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 3, 5, 7, 11])

b0 , b1 = 0, 0 
alpha = 0.01
epochs = 1000

for i in range(epochs):
    y_pred = b0 + b1 * x
    error = y - y_pred
    b0 += alpha * np.sum(error)
    b1 += alpha * np.sum(error * x)

print("Simple Error Regression: b0 =", b0, "b1 =", b1)




# Absolute Error (Sum of Absolute Errors)
"""
S(E) = 1/m Σ |Yi - Y^i|
"""



import numpy as np

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 3, 5, 7, 11])

b0 , b1 = 0, 0 
alpha = 0.01
epochs = 1000

for i in range(epochs):
    y_pred = b0 + b1 * x
    error = y - y_pred
    b0 += alpha * np.sum(np.sign(error))
    b1 += alpha * np.sum(np.sign(error) * x)

print("Absolute Error Regression: b0 =", b0, "b1 =", b1)




# Square Error (Sum of Squared Errors)
"""
S(E) = 1/m Σ (Yi - Y^i)^2
"""
import numpy as np
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 3, 5, 7, 11])
b0 , b1 = 0, 0
alpha = 0.01
epochs = 1000
for i in range(epochs):
    y_pred = b0 + b1 * x
    error = y - y_pred
    b0 += alpha * (-2 * error).sum() / len(y)
    b1 += alpha * (-2 * (error * x)).sum() / len(y)

print("Square Error Regression: b0 =", b0, "b1 =", b1)






# Make implementation for linear regression algorithm by 3 ways ( simple, absolute, square ) (with torch)

# Simple Error (Sum of Errors) (with torch)
"""
S(E) = Σ (Yi - Y^i)
"""
import torch
import torch.nn as nn
import torch.optim as optim
X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]])  
model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.01)
for epoch in range(1000):
    Y_pred = model(X)
    loss = torch.sum(Y - Y_pred)   

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Simple Error Regression:", list(model.parameters()))


# Absolute Error (Sum of Absolute Errors) (with torch)
"""
S(E) = 1/m Σ |Yi - Y^i|
"""
import torch
import torch.nn as nn
import torch.optim as optim
X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]])  
model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.01)

for epoch in range(1000):
    Y_pred = model(X)
    loss = torch.mean(torch.abs(Y - Y_pred))   

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Absolute Error Regression:", list(model.parameters()))



# Square Error (Sum of Squared Errors) (with torch)
"""
S(E) = 1/m Σ (Yi - Y^i)^2
"""
import torch
import torch.nn as nn
import torch.optim as optim
X = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
Y = torch.tensor([[2.0], [4.0], [6.0], [8.0], [10.0]])  
model = nn.Linear(1, 1)
optimizer = optim.SGD(model.parameters(), lr=0.01)

criterion = nn.MSELoss()  

for epoch in range(1000):
    Y_pred = model(X)
    loss = criterion(Y_pred, Y)   

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Squared Error Regression:", list(model.parameters()))
