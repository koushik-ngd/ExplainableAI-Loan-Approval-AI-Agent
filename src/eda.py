import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

def perform_eda(data_path, output_dir):
    """
    Reads data, performs EDA, and saves plots to output_dir.
    """
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Check for missing values
    print("Missing Values:\n", df.isnull().sum())
    
    # 1. Target Variable Distribution
    plt.figure()
    sns.countplot(x='Loan_Status', data=df)
    plt.title('Distribution of Loan Status')
    plt.savefig(os.path.join(output_dir, '01_loan_status_dist.png'))
    plt.close()
    
    # 2. Numerical Distributions
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
    for col in num_cols:
        plt.figure()
        sns.histplot(df[col], kde=True)
        plt.title(f'Distribution of {col}')
        plt.savefig(os.path.join(output_dir, f'02_dist_{col}.png'))
        plt.close()

    # 3. Categorical vs Target
    cat_cols = ['Gender', 'Married', 'Education', 'Credit_History', 'Property_Area']
    for col in cat_cols:
        plt.figure()
        sns.countplot(x=col, hue='Loan_Status', data=df)
        plt.title(f'{col} vs Loan Status')
        plt.savefig(os.path.join(output_dir, f'03_cat_{col}_vs_target.png'))
        plt.close()
        
    # 4. Correlation Heatmap
    # Encode categoricals temporarily for correlation
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include=['object']).columns:
        df_encoded[col] = df_encoded[col].astype('category').cat.codes
        
    plt.figure(figsize=(12, 10))
    sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Matrix')
    plt.savefig(os.path.join(output_dir, '04_correlation_heatmap.png'))
    plt.close()
    
    print(f"EDA plots saved to {output_dir}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'loan_data.csv')
    output_dir = os.path.join(base_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    perform_eda(data_path, output_dir)
