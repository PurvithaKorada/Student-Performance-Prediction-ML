
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create models folder
os.makedirs("models", exist_ok=True)

# Load processed dataset
df = pd.read_csv("dataset/student_processed.csv")

# Separate input features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("========== DATA SPLITTING ==========")
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])
print("Number of features:", X.shape[1])

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []
trained_models = {}

# Train and evaluate models
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = model

    print("MAE:", round(mae, 3))
    print("MSE:", round(mse, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

# Compare model performance
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Select model with lowest MAE
best_model_name = results_df.loc[
    results_df["MAE"].idxmin(), "Model"
]

best_model = trained_models[best_model_name]

# Save best model and feature information
joblib.dump({
    "model": best_model,
    "features": X.columns.tolist(),
    "model_name": best_model_name
}, "models/best_student_performance_model.pkl")

print("\n========== BEST MODEL ==========")
print("Selected Model:", best_model_name)

# Generate sample predictions
sample_predictions = best_model.predict(X_test.iloc[:5])

print("\n========== SAMPLE PREDICTIONS ==========")

for actual, predicted in zip(
    y_test.iloc[:5], sample_predictions
):
    print(
        "Actual Grade:", actual,
        "| Predicted Grade:", round(predicted, 2)
    )

# Save model comparison results
results_df.to_csv(
    "outputs/model_comparison.csv", index=False
)

print("\nModel training completed successfully!")
print("Best model saved in models folder.")
