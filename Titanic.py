import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Data load karo
df = pd.read_csv("train.csv")

# Step 1 — Data Clean karo
# Age ki missing values mean se bharo
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Embarked ki missing values mode se bharo
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin drop karo — bohot zyada missing hai
df = df.drop(columns=["Cabin", "Ticket", "Name", "PassengerId"])

# Step 2 — Text ko numbers mein convert karo
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Step 3 — Features aur Label
X = df.drop(columns=["Survived"])
y = df["Survived"]

# Step 4 — Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5 — Model Training




model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Step 6 — Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.1f}%")

# Step 7 — Naya Passenger Predict karna

new_passenger = np.array([[1, 1, 25, 0, 0, 100, 1, 1, 1]])
result = model.predict(new_passenger)
print(f"Passenger Survived: {'Yes ✅' if result[0] == 1 else 'No ❌'}")