import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# 1. Load the generated dataset
dataset = pd.read_csv('social_ads.csv')
X = dataset.iloc[:, [2, 3]].values  # Features: Age, Salary
y = dataset.iloc[:, 4].values       # Target: Purchased

# 2. Split into Training and Test sets (25% test size)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# 3. FEATURE SCALING (Crucial for KNN marks!)
# KNN is distance-based; scaling ensures Salary doesn't drown out Age.
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# 4. Fit KNN to the Training set
# Using p=2 for Euclidean Distance and an odd K to avoid ties
classifier = KNeighborsClassifier(n_neighbors=5, weights='distance', metric='minkowski', p=2)
classifier.fit(X_train, y_train)

# 5. Predict and Evaluate
y_pred = classifier.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

print("--- Lab 04 Results ---")
print("Confusion Matrix:\n", cm)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")

# --- BONUS TASK: ELBOW METHOD ---
error_rate = []

# Testing K values from 1 to 20
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred_k = knn.predict(X_test)
    error_rate.append(np.mean(pred_k != y_test))

# Plot the results
plt.figure(figsize=(8, 4))
plt.plot(range(1, 21), error_rate, color='blue', linestyle='dashed', marker='o', markerfacecolor='red')
plt.title('Error Rate vs. K Value')
plt.xlabel('K')
plt.ylabel('Error Rate')
plt.show()

# Find the lowest error K
best_k = error_rate.index(min(error_rate)) + 1
print(f"Extra Points: The Optimal K for this data is {best_k}")