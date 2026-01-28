import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=3276):
    """Generates synthetic water quality data mimicking the Kaggle dataset."""
    
    np.random.seed(42)
    
    data = {
        'ph': np.random.normal(7.08, 1.59, num_samples),
        'Hardness': np.random.normal(196.37, 32.88, num_samples),
        'Solids': np.random.normal(22014.09, 8768.57, num_samples),
        'Chloramines': np.random.normal(7.12, 1.58, num_samples),
        'Sulfate': np.random.normal(333.78, 41.42, num_samples),
        'Conductivity': np.random.normal(426.21, 80.82, num_samples),
        'Organic_carbon': np.random.normal(14.28, 3.31, num_samples),
        'Trihalomethanes': np.random.normal(66.40, 16.18, num_samples),
        'Turbidity': np.random.normal(3.97, 0.78, num_samples),
        'Potability': np.random.choice([0, 1], size=num_samples, p=[0.61, 0.39]) # Roughly original class balance
    }
    
    # Introduce some missing values as in the original dataset
    for col in ['ph', 'Sulfate', 'Trihalomethanes']:
        mask = np.random.choice([True, False], size=num_samples, p=[0.15, 0.85])
        data[col] = np.where(mask, np.nan, data[col])
        
    df = pd.DataFrame(data)
    
    # Clip values to realistic ranges (non-negative)
    numeric_cols = df.columns.drop('Potability')
    df[numeric_cols] = df[numeric_cols].clip(lower=0)
    
    return df

if __name__ == "__main__":
    output_path = os.path.join(os.path.dirname(__file__), '../data/water_potability.csv')
    
    if os.path.exists(output_path):
        print(f"Data file already exists at {output_path}. Skipping generation.")
    else:
        print("Generating synthetic dataset...")
        df = generate_synthetic_data()
        df.to_csv(output_path, index=False)
        print(f"Synthetic dataset saved to {output_path}")
        print("\nHead of the dataset:")
        print(df.head())
