
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create output folder
os.makedirs("outputs/visualizations", exist_ok=True)

# Load processed dataset
df = pd.read_csv("dataset/student_processed.csv")

X = df.drop("G3", axis=1)
y = df["G3"]

# Recreate the same testing split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load saved best model
saved_data = joblib.load(
    "models/best_student_performance_model.pkl"
)

model = saved_data["model"]

# Generate predictions
predictions = model.predict(X_test)

# Evaluation metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("========== FINAL MODEL EVALUATION ==========")
print("Selected Model:", saved_data["model_name"])
print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# Actual vs Predicted graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions, alpha=0.7)
plt.plot([0, 20], [0, 20], "r--")
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")
plt.tight_layout()
plt.savefig(
    "outputs/visualizations/actual_vs_predicted.png"
)
plt.show()

# Residual plot
residuals = y_test - predictions

plt.figure(figsize=(8, 5))
plt.scatter(predictions, residuals, alpha=0.7)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Grades")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.tight_layout()
plt.savefig(
    "outputs/visualizations/residual_plot.png"
)
plt.show()

# Save prediction results
prediction_results = pd.DataFrame({
    "Actual Grade": y_test.values,
    "Predicted Grade": np.round(predictions, 2),
    "Residual": np.round(residuals.values, 2)
})

prediction_results.to_csv(
    "outputs/prediction_results.csv",
    index=False
)

print("\n========== SAMPLE PREDICTION RESULTS ==========")
print(prediction_results.head(10).to_string(index=False))

print("\nEvaluation completed successfully!")
