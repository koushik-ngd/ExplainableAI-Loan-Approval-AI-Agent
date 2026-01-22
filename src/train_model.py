import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

def train_and_explain(data_path, output_dir):
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # 1. Preprocessing
    X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = df['Loan_Status'].map({'Y': 1, 'N': 0})
    
    # Identify cat and num columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
    
    # Create Transformers
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Model Training
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    results = {}
    best_model = None
    best_score = 0
    best_model_name = ""
    pipeline_for_shap = None
    
    for name, model in models.items():
        print(f"Training {name}...")
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                              ('classifier', model)])
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}
        print(f"{name} Results: Acc={acc:.4f}, F1={f1:.4f}")
        
        # Save Confusion Matrix
        plt.figure()
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        filename = f"cm_{name.replace(' ', '_').lower()}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()
        
        if f1 > best_score:
            best_score = f1
            best_model = clf
            best_model_name = name
            pipeline_for_shap = clf

    # Save Metrics
    results_df = pd.DataFrame(results).T
    print("\nModel Comparison:")
    print(results_df)
    results_df.to_csv(os.path.join(output_dir, 'model_metrics.csv'))
    
    # 3. Explainable AI with SHAP
    print(f"\nGeneraring SHAP explanations for best model: {best_model_name}")
    
    # To use SHAP with pipeline, we usually explain the model on the transformed data
    # Or use a KernelExplainer on the pipeline predict function (slower)
    # For Tree models (RandomForest), TreeExplainer is faster but requires transformed input.
    
    model_step = best_model.named_steps['classifier']
    preprocessor_step = best_model.named_steps['preprocessor']
    
    # Transform data
    X_train_transformed = preprocessor_step.transform(X_train)
    X_test_transformed = preprocessor_step.transform(X_test)
    
    # Get feature names
    # Numerical
    feature_names = list(numerical_cols)
    # Categorical
    cat_feature_names = preprocessor_step.named_transformers_['cat'].get_feature_names_out(categorical_cols)
    feature_names.extend(cat_feature_names)
    
    # Create Explainer
    try:
        if isinstance(model_step, RandomForestClassifier):
            print("Using TreeExplainer...")
            explainer = shap.TreeExplainer(model_step)
            shap_values = explainer.shap_values(X_test_transformed, check_additivity=False)
            
            print(f"SHAP values type: {type(shap_values)}")
            if isinstance(shap_values, list):
                print(f"SHAP values list length: {len(shap_values)}")
                shap_vals_class1 = shap_values[1]
            elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
                 print(f"SHAP values shape: {shap_values.shape}")
                 shap_vals_class1 = shap_values[:, :, 1]
            else:
                print(f"SHAP values shape: {getattr(shap_values, 'shape', 'Unknown')}")
                shap_vals_class1 = shap_values
        else:
            print("Using LinearExplainer...")
            # Logistic Regression -> LinearExplainer
            explainer = shap.LinearExplainer(model_step, X_train_transformed, feature_perturbation="interventional")
            shap_values = explainer.shap_values(X_test_transformed)
            
            print(f"SHAP values type: {type(shap_values)}")
            if isinstance(shap_values, list):
                 shap_vals_class1 = shap_values[1]
            else:
                 shap_vals_class1 = shap_values

        print(f"SHAP values (class 1) shape: {getattr(shap_vals_class1, 'shape', 'Unknown')}")
    except Exception as e:
        print(f"Error calculating SHAP values: {e}")
        # Construct specific empty or dummy to allow script to finish if needed, or just re-raise
        raise e

    # 1. Global Feature Importance (Summary Plot)
    plt.figure()
    shap.summary_plot(shap_vals_class1, X_test_transformed, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(output_dir, 'shap_summary_plot.png'), bbox_inches='tight')
    plt.close()
    
    # 2. Bar Plot
    plt.figure()
    shap.summary_plot(shap_vals_class1, X_test_transformed, feature_names=feature_names, plot_type="bar", show=False)
    plt.savefig(os.path.join(output_dir, 'shap_bar_plot.png'), bbox_inches='tight')
    plt.close()
    
    # 3. Local Explanation (Force Plot for one instance)
    # We'll save the html for interactive view
    # Pick an instance where loan was rejected but close (or just first one)
    idx = 0
    # Handle expected_value (base value) which can be list or scalar
    expected_val = explainer.expected_value
    print(f"Expected value type: {type(expected_val)}")
    if isinstance(expected_val, list):
         print(f"Expected value list len: {len(expected_val)}")
         base_value = expected_val[1]
    elif isinstance(expected_val, np.ndarray) and expected_val.size > 1:
         print(f"Expected value array shape: {expected_val.shape}")
         base_value = expected_val[1]
    else:
         print(f"Expected value is scalar or single element: {expected_val}")
         base_value = expected_val

    shap.initjs()
    force_plot = shap.force_plot(base_value, shap_vals_class1[idx], X_test_transformed[idx], feature_names=feature_names, show=False)
    shap.save_html(os.path.join(output_dir, 'shap_force_plot_idx0.html'), force_plot)
    
    print(f"SHAP plots saved to {output_dir}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'loan_data.csv')
    output_dir = os.path.join(base_dir, 'results')
    train_and_explain(data_path, output_dir)
