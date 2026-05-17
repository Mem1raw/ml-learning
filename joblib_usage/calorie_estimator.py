import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

np.random.seed(42)
num_people = 150

steps = np.random.randint(2000, 20000, num_people)
ages = np.random.randint(18, 70, num_people)
genders = np.random.randint(0, 2, num_people)
weights = np.random.randint(50, 120, num_people)

X = np.column_stack((steps, ages, genders, weights))

metabolism_noise = np.random.normal(0, 30, num_people)

y = (steps * 0.04) - (ages * 0.8) + (weights * 1.5) + (genders * -20) + 50 + metabolism_noise

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, 'calorie_ml.pkl')

test_predictions = model.predict(X_test)
mse = mean_squared_error(y_test, test_predictions)

print("--- DATASET INFO ---")
print(f"Total Data Count: {len(X)}")
print(f"Training Data: {len(X_train)} | Test Data: {len(X_test)}")
print(f"Model Test Error (MSE): {mse:.2f}")

print("\n--- RULES LEARNED BY THE MODEL ---")
print(f"Effect of 1 Step on calories: {model.coef_[0]:.4f}")
print(f"Effect of 1 Year of Age on calories: {model.coef_[1]:.4f}")
print(f"Effect of Weight on calories: {model.coef_[3]:.4f}")

new_person = np.array([[8000, 22, 0, 70]])
new_prediction = model.predict(new_person)
print(f"\n--- NEW PREDICTION ---")
print(f"8000 steps, 22 years old, Male(0), 70 kg -> Estimated Calories: {new_prediction[0]:.2f}")

plt.figure(figsize=(8, 6))

plt.scatter(y_test, test_predictions, color='blue', alpha=0.7, label='Model Predictions')

min_value = min(y_test.min(), test_predictions.min())
max_value = max(y_test.max(), test_predictions.max())
plt.plot([min_value, max_value], [min_value, max_value], color='red', linewidth=2, linestyle='--', label='Perfect Prediction Line')

plt.title('Actual Calories vs Predicted Calories', fontsize=14)
plt.xlabel('Actual Calories (y_test)', fontsize=12)
plt.ylabel('Model Prediction', fontsize=12)

plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.show()