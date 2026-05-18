import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression


file_path = 'titanic.csv'
df = pd.read_csv(file_path)

df = df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna('S')
df['Fare'] = df['Fare'].fillna(df['Fare'].median())

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

X = df.drop('Survived', axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

coefficients = model.coef_[0]
feature_names = X.columns

plt.figure(figsize=(10, 6))

colors = ['green' if x > 0 else 'red' for x in coefficients]
plt.bar(feature_names, coefficients, color=colors)

plt.title('Titanic: Which Factors Affected Survival?', fontsize=14, fontweight='bold')
plt.xlabel('Passenger Features', fontsize=12)
plt.ylabel('Impact Power (Coefficient)', fontsize=12)

plt.axhline(0, color='black', linewidth=1)

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()