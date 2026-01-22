import pandas as pd
import numpy as np
import os

def generate_loan_data(n_samples=1000, seed=42):
    """
    Generates a synthetic loan prediction dataset.
    """
    np.random.seed(seed)
    
    # 1. Generate Features
    # IDs
    loan_ids = [f"LP{i:05d}" for i in range(1, n_samples + 1)]
    
    # Gender (Male/Female) - Skewed towards Male usually in these datasets
    gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.7, 0.3])
    
    # Married (Yes/No)
    married = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
    
    # Dependents (0, 1, 2, 3+)
    dependents = np.random.choice(['0', '1', '2', '3+'], n_samples, p=[0.5, 0.2, 0.2, 0.1])
    
    # Education (Graduate/Not Graduate)
    education = np.random.choice(['Graduate', 'Not Graduate'], n_samples, p=[0.75, 0.25])
    
    # Self_Employed (Yes/No)
    self_employed = np.random.choice(['Yes', 'No'], n_samples, p=[0.15, 0.85])
    
    # ApplicantIncome (Log-normal distribution to simulate income)
    applicant_income = np.round(np.random.lognormal(mean=8, sigma=0.8, size=n_samples)).astype(int)
    
    # CoapplicantIncome (Many 0s, some with income)
    # 60% chance of 0 coapplicant income
    coapplicant_income = np.where(np.random.rand(n_samples) > 0.6, 
                                  np.round(np.random.lognormal(mean=7.5, sigma=0.8, size=n_samples)), 
                                  0).astype(int)
    
    # LoanAmount (correlated with Income usually)
    # Base amount + factor of income + noise
    total_income = applicant_income + coapplicant_income
    loan_amount = np.round(total_income * 0.03 + np.random.normal(50, 20, n_samples)).astype(int)
    loan_amount = np.maximum(loan_amount, 10) # Minimum 10k
    
    # Loan_Amount_Term (360 is most common)
    term_options = [120, 180, 240, 300, 360, 480]
    term_probs = [0.02, 0.05, 0.05, 0.08, 0.75, 0.05]
    loan_amount_term = np.random.choice(term_options, n_samples, p=term_probs)
    
    # Credit_History (1.0 - Good, 0.0 - Bad)
    credit_history = np.random.choice([1.0, 0.0], n_samples, p=[0.8, 0.2])
    
    # Property_Area
    property_area = np.random.choice(['Urban', 'Semiurban', 'Rural'], n_samples)
    
    # 2. Logic for Target Variable (Loan_Status)
    # Logic: High Credit History has huge impact. 
    # High Income/Loan ratio helps.
    
    score = np.zeros(n_samples)
    
    # Strong weight on Credit History
    score += (credit_history * 10) 
    
    # Income to Loan Ratio (Ability to pay)
    ratio = total_income / (loan_amount * 1000 / loan_amount_term) # Monthly income vs Monthly payment approx
    score += np.log1p(ratio) * 2
    
    # Property bias (Semiurban often has better rates in some datasets)
    score += np.where(property_area == 'Semiurban', 1, 0)
    
    # Education bias
    score += np.where(education == 'Graduate', 1, 0)
    
    # Marriage stability bias
    score += np.where(married == 'Yes', 0.5, 0)
    
    # Add random noise
    score += np.random.normal(0, 2, n_samples)
    
    # Threshold for approval
    threshold = np.percentile(score, 40) # Approx 60% approval rate
    loan_status = np.where(score > threshold, 'Y', 'N')
    
    # Create DataFrame
    df = pd.DataFrame({
        'Loan_ID': loan_ids,
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_amount_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,
        'Loan_Status': loan_status
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic loan data...")
    df = generate_loan_data(1000)
    
    output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'loan_data.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    print(df.head())
