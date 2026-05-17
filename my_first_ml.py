import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

X = np.array([[3000], [5000], [7000], [10000], [12000], [15000]])
y = np.array([150, 250, 320, 450, 520, 610])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)

print(f"Mean squared error on test data: {mse}")

new_steps = np.array([[8500]])
new_prediction = model.predict(new_steps)
print(f"Estimated calories burned for 8500 steps: {new_prediction[0]:.2f}")