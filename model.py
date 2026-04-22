import pandas as pd
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("data.csv")

# Features and target
X = data[["hours", "attendance", "previous_score"]]
y = data["final_score"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
import pickle
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved!")