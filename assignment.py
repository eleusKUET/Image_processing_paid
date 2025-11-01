import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Load the Iris dataset
iris = datasets.load_iris()
X = iris.data  # Features
y = (iris.target == 0).astype(int)  # Setosa (1) vs. Not Setosa (0)

# Shuffle and split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Data Preparation Completed!\n")

# Train the model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions on test data
y_pred = model.predict(X_test)

print("Model Training Completed!\n")

# Compute Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("Confusion Matrix:\n", conf_matrix)
print(f"Accuracy: {accuracy:.2f}\n")

# Compute precision and recall
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}\n")

# Calculate the F1 Score
f1 = f1_score(y_test, y_pred)

print(f"F1 Score: {f1:.2f}")
