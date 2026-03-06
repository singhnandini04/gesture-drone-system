import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("dataset/gestures.csv", header=None)

# Features = everything except last column
X = df.iloc[:, :-1]

# Labels = last column
y = df.iloc[:, -1]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestClassifier()

# Train
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

# Save model
with open("gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model saved as gesture_model.pkl")
