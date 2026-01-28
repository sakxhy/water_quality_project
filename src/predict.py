import joblib
import os
import argparse
import numpy as np

def load_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'water_quality_model.pkl')
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please run src/train.py first.")
        return None
        
    return joblib.load(model_path)

def get_prediction(ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity):
    """
    Returns the prediction result as a dictionary.
    """
    model = load_model()
    if model is None:
        return None

    features = np.array([[ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]])
    
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]
    
    return {
        "is_potable": bool(prediction == 1),
        "probability": probability,
        "status": "Potable (Safe to drink)" if prediction == 1 else "Not Potable (Unsafe)"
    }

def predict_water_quality(ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity):
    result = get_prediction(ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity)
    
    if result:
        print("\n--- Water Quality Prediction ---")
        print(f"Potability Status: {result['status']}")
        print(f"Confidence (Potable): {result['probability']:.2%}")
        print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict water quality based on parameters.")
    
    # Set defaults to None so we can detect if the user provided them
    parser.add_argument('--ph', type=float, default=None, help='pH of water (0-14)')
    parser.add_argument('--hardness', type=float, default=None, help='Hardness (mg/L)')
    parser.add_argument('--solids', type=float, default=None, help='Total Dissolved Solids (ppm)')
    parser.add_argument('--chloramines', type=float, default=None, help='Chloramines (ppm)')
    parser.add_argument('--sulfate', type=float, default=None, help='Sulfate (mg/L)')
    parser.add_argument('--conductivity', type=float, default=None, help='Conductivity (μS/cm)')
    parser.add_argument('--organic_carbon', type=float, default=None, help='Organic Carbon (ppm)')
    parser.add_argument('--trihalomethanes', type=float, default=None, help='Trihalomethanes (μg/L)')
    parser.add_argument('--turbidity', type=float, default=None, help='Turbidity (NTU)')
    
    args = parser.parse_args()
    
    # Check if any argument is missing (None)
    # If ANY arg is provided, we assume the user wants CLI mode and fill others with averages/defaults if specific logic is needed,
    # OR we can just check if ALL are None to trigger interactive mode.
    # Let's enforce interactive mode if NO args are passed.
    
    params = vars(args)
    if all(v is None for v in params.values()):
        print("No arguments provided. Entering interactive mode...")
        try:
            ph = float(input("Enter pH (0-14) [e.g. 7.0]: "))
            hardness = float(input("Enter Hardness (mg/L) [e.g. 196.0]: "))
            solids = float(input("Enter Solids (ppm) [e.g. 22014.0]: "))
            chloramines = float(input("Enter Chloramines (ppm) [e.g. 7.1]: "))
            sulfate = float(input("Enter Sulfate (mg/L) [e.g. 333.0]: "))
            conductivity = float(input("Enter Conductivity (μS/cm) [e.g. 426.0]: "))
            organic_carbon = float(input("Enter Organic Carbon (ppm) [e.g. 14.0]: "))
            trihalomethanes = float(input("Enter Trihalomethanes (μg/L) [e.g. 66.0]: "))
            turbidity = float(input("Enter Turbidity (NTU) [e.g. 3.9]: "))
            
            predict_water_quality(
                ph, hardness, solids, chloramines, sulfate,
                conductivity, organic_carbon, trihalomethanes, turbidity
            )
        except ValueError:
            print("Invalid input! Please enter numeric values.")
    else:
        # If some args are present, fill missing ones with defaults or error out?
        # For simplicity, let's fill missing ones with dataset averages (the previous defaults)
        defaults = {
            'ph': 7.0, 'hardness': 196.0, 'solids': 22014.0, 'chloramines': 7.1,
            'sulfate': 333.0, 'conductivity': 426.0, 'organic_carbon': 14.0,
            'trihalomethanes': 66.0, 'turbidity': 3.9
        }
        
        final_params = {}
        for k, v in params.items():
            if v is None:
                final_params[k] = defaults[k]
                print(f"Using default for {k}: {defaults[k]}")
            else:
                final_params[k] = v
        
        predict_water_quality(
            final_params['ph'], final_params['hardness'], final_params['solids'],
            final_params['chloramines'], final_params['sulfate'], final_params['conductivity'],
            final_params['organic_carbon'], final_params['trihalomethanes'], final_params['turbidity']
        )
