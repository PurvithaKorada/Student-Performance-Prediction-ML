
import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

print("========== BEFORE CLEANING ==========")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

# Handle missing values
for column in df.columns:
    if df[column].isnull().any():
        if df[column].dtype in ["int64", "float64"]:
            df[column] = df[column].fillna(df[column].median())
        else:
            df[column] = df[column].fillna(df[column].mode()[0])

# Remove duplicate records
df = df.drop_duplicates()

# Separate features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=np.number).columns
categorical_features = X.select_dtypes(include="str").columns

# Encode categorical features
X_encoded = pd.get_dummies(
    X,
    columns=categorical_features,
    drop_first=True,
    dtype=int
)

# Combine processed features and target
processed_df = X_encoded.copy()
processed_df["G3"] = y

# Save cleaned dataset
df.to_csv("dataset/student_cleaned.csv", index=False)

# Save encoded dataset
processed_df.to_csv("dataset/student_processed.csv", index=False)

print("\n========== AFTER CLEANING ==========")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

print("\n========== FEATURE INFORMATION ==========")
print("Numerical Features:", list(numerical_features))
print("Categorical Features:", list(categorical_features))

print("\n========== ENCODED DATASET ==========")
print("Processed Shape:", processed_df.shape)
print(processed_df.head())

print("\nTarget Variable: G3")
print("Target Shape:", y.shape)

print("\nCleaned and processed datasets saved successfully!")
