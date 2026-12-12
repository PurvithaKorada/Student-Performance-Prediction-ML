
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create visualization folder
os.makedirs("outputs/visualizations", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/student_cleaned.csv")

sns.set_theme(style="whitegrid")

# 1. Bar Chart: Study Time vs Average Final Grade
study_performance = df.groupby("studytime")["G3"].mean()

plt.figure(figsize=(8, 5))
study_performance.plot(kind="bar")
plt.title("Study Time vs Average Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Average Final Grade (G3)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/visualizations/bar_chart.png")
plt.show()

# 2. Line Chart: Age vs Average Final Grade
age_performance = df.groupby("age")["G3"].mean()

plt.figure(figsize=(8, 5))
plt.plot(age_performance.index, age_performance.values, marker="o")
plt.title("Age vs Average Final Grade")
plt.xlabel("Student Age")
plt.ylabel("Average Final Grade (G3)")
plt.tight_layout()
plt.savefig("outputs/visualizations/line_chart.png")
plt.show()

# 3. Histogram: Distribution of Final Grades
plt.figure(figsize=(8, 5))
plt.hist(df["G3"], bins=10, edgecolor="black")
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("outputs/visualizations/histogram.png")
plt.show()

# 4. Scatter Plot: G1 vs G3
plt.figure(figsize=(8, 5))
plt.scatter(df["G1"], df["G3"], alpha=0.7)
plt.title("First Period Grade vs Final Grade")
plt.xlabel("First Period Grade (G1)")
plt.ylabel("Final Grade (G3)")
plt.tight_layout()
plt.savefig("outputs/visualizations/scatter_plot.png")
plt.show()

# 5. Correlation Heatmap
numerical_df = df.select_dtypes(include="number")
correlation = numerical_df.corr()

plt.figure(figsize=(12, 9))
sns.heatmap(correlation, annot=True, cmap="coolwarm",
            fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap of Student Performance")
plt.tight_layout()
plt.savefig("outputs/visualizations/correlation_heatmap.png")
plt.show()

print("\nAll 5 visualizations created successfully!")

print("\n========== STUDY TIME ANALYSIS ==========")
print(study_performance)

print("\n========== AGE ANALYSIS ==========")
print(age_performance)

print("\n========== FINAL GRADE STATISTICS ==========")
print(df["G3"].describe())

print("\n========== CORRELATION WITH FINAL GRADE ==========")
print(correlation["G3"].sort_values(ascending=False))
