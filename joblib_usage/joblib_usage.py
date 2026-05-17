import joblib
import numpy as np

loaded_model = joblib.load('calorie_ml.pkl')

newPerson = np.array([[15000,23,1,70]])

result = loaded_model.predict(newPerson)

print(f"Estimated calorie burn for the data: {result[0]:.2f} kcal")


