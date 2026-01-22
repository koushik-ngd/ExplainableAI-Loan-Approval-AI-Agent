# Loan Approval Prediction with Explainable AI

## Overview
This project aims to predict loan approval status using machine learning and explain the model's decisions using SHAP (SHapley Additive exPlanations). The goal is to build a transparent and interpretable AI system that not only predicts outcomes but also provides reasons for those predictions, which is crucial in the financial sector.

## Technologies Used
- **Python**: Core programming language.
- **pandas & numpy**: Data manipulation and numerical operations.
- **scikit-learn**: Machine learning model building and evaluation.
- **matplotlib & seaborn**: Data visualization (EDA).
- **shap**: Explainable AI library for interpreting model predictions.

## Project Structure
```
loan-approval-explainable-ai/
├── data/               # Contains the dataset (loan_data.csv)
├── notebooks/          # Juypter notebooks for EDA and Modeling
├── src/                # Python scripts for data generation and utilities
├── results/            # Results (plots, metrics)
└── README.md           # Project documentation
```

## How to Run Locally
1. **Clone the repository** (or download the folder).
2. **Install dependencies**:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn shap
   ```
3. **Generate Data** (if `data/loan_data.csv` is missing):
   ```bash
   python src/generate_data.py
   ```
4. **Run the Analysis**:
   Open the notebooks in the `notebooks/` directory to see the step-by-step analysis and model training.

## Methodology
1. **Data Preprocessing**: Handling missing values, encoding categorical variables, and scaling.
2. **EDA**: Analyzing feature distributions and correlations.
3. **Modeling**: Training Logistic Regression and Random Forest models.
4. **Evaluation**: Comparing models using technical metrics (Accuracy, F1-score).
5. **Explainability**: Using SHAP to provide global and local explanations for the model's decisions.
