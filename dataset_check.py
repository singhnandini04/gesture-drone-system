import pandas as pd

df = pd.read_csv("dataset/gestures.csv", header=None)

print("\nSample count per gesture:\n")
print(df.iloc[:, -1].value_counts())
