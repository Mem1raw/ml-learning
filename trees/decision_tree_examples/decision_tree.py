import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

data = {
    'Age': [22, 25, 47, 52, 46, 56, 27, 32, 21, 36],
    'Salary': [20000, 25000, 80000, 100000, 95000, 120000, 30000, 45000, 22000, 60000],
    'Purchased': [0, 0, 1, 1, 1, 1, 0, 1, 0, 0]
}
df = pd.DataFrame(data)

X = df[['Age', 'Salary']]
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

plt.figure(figsize=(10, 6))
plot_tree(model,
          feature_names=['Age', 'Salary'],
          class_names=['Not Purchased', 'Purchased'],
          filled=True,
          rounded=True)
plt.title("Decision Tree Logic")
plt.show()