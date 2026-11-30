# Task 3: Wine Classification App

# Step 1: Import Libraries
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# Step 2: Load Wine Dataset
wine = load_wine()

X = wine.data
y = wine.target

print("Wine Classification Application")
print("--------------------------------")


# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Step 4: Train Decision Tree Model
model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)


# Step 5: Evaluate Model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")


# Step 6: Take User Input
print("\nEnter Wine Characteristics:")

feature_names = wine.feature_names

user_input = []

for feature in feature_names:
    while True:
        try:
            value = float(input(f"Enter {feature}: "))
            user_input.append(value)
            break
        except ValueError:
            print("Please enter a valid number.")


# Step 7: Predict Wine Class
input_data = np.array(user_input).reshape(1, -1)

prediction = model.predict(input_data)

predicted_class = wine.target_names[prediction[0]]


# Step 8: Display Result
print("\n-----------------------------")
print("WINE CLASS PREDICTION")
print("-----------------------------")

print("Predicted Wine Class:", predicted_class)
print("Prediction Successful!")
