import pandas as pd
import numpy as np

def load_data(filepath='data/water_potability.csv'):
    """Loads the water quality dataset."""
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

def clean_data(df):
    """
    Handles missing values by filling with the mean of the column.
    """
    if df is None:
        return None
        
    # Impute missing values with mean
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mean(), inplace=True)
            
    return df

if __name__ == "__main__":
    # Test loading
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'water_potability.csv')
    
    df = load_data(data_path)
    if df is not None:
        print(f"Loaded data shape: {df.shape}")
        print(f"Missing values before cleaning:\n{df.isnull().sum()}")
        
        df_clean = clean_data(df)
        print(f"Missing values after cleaning:\n{df_clean.isnull().sum()}")
