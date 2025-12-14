import pandas as pd
from sklearn.linear_model import LogisticRegression

INPUT_FILE = "data/security_events.csv"
OUTPUT_FILE = "output/predictions.csv"

df = pd.read_csv(INPUT_FILE)

X = df.drop("label", axis=1)
y = df["label"]

model = LogisticRegression()
model.fit(X, y)

df["prediction"] = model.predict(X)

df.to_csv(OUTPUT_FILE, index=False)

print("Model trained and predictions generated.")

# Explainability
importance = pd.DataFrame({
    "feature": X.columns,
    "weight": model.coef_[0]
}).sort_values(by="weight", ascending=False)

print("\nFeature Importance:")
print(importance)
