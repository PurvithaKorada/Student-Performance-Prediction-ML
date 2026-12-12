# Student Performance Prediction Using Machine Learning

## Project Overview
This project predicts students' final academic grades using machine learning techniques. It uses student academic and demographic information from the UCI Student Performance Dataset.

## Objectives
- Collect and preprocess student data.
- Perform exploratory data analysis.
- Develop and compare machine learning regression models.
- Predict final student grades.
- Evaluate model performance using regression metrics.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib

## Dataset
UCI Student Performance Dataset – Mathematics (`student-mat.csv`).

- Records: 395
- Original attributes: 33
- Target variable: G3 (Final Grade)

## Machine Learning Models
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Model Evaluation
The Decision Tree Regressor was selected based on the lowest Mean Absolute Error.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.647 | 2.378 | 0.724 |
| Decision Tree | 1.139 | 2.050 | 0.795 |
| Random Forest | 1.165 | 1.949 | 0.815 |

## Project Structure
- dataset/ – Original and processed datasets
- notebooks/ – Jupyter Notebook
- src/ – Python source files
- outputs/ – Results and visualizations
- models/ – Saved trained model
- reports/ – Project documentation
- screenshots/ – Project screenshots

## How to Run
1. Install dependencies using `pip install -r requirements.txt`.
2. Run `python src/data_preprocessing.py`.
3. Run `python src/eda.py`.
4. Run `python src/model_training.py`.
5. Run `python src/model_evaluation.py`.

## Conclusion
The project demonstrates a complete machine learning workflow, from dataset collection and preprocessing to model training, prediction and evaluation.

## Future Scope
- Use more student records.
- Explore additional prediction algorithms.
- Improve model generalization.
- Develop a web-based student performance prediction application.