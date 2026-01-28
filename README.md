# Water Quality Classification Project

This project uses Machine Learning to classify water quality based on potability metrics.
It uses a Random Forest Classifier trained on water quality parameters.

## Project Structure
```
water_quality_project/
├── data/
│   └── water_potability.csv  (Dataset)
├── models/
│   └── water_quality_model.pkl (Trained Model)
├── src/
│   ├── data_loader.py        (Data loading & cleaning)
│   ├── generate_data.py      (Synthetic data generator)
│   ├── train.py              (Model training script)
│   └── predict.py            (Inference script)
├── requirements.txt
└── README.md
```

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Data**:
   The project will automatically generate a synthetic dataset if `data/water_potability.csv` is missing.
   If you have the real Kaggle dataset, place it in `data/water_potability.csv`.

## Usage

### 1. Train the Model
Train the Random Forest model using the dataset.
```bash
python3 src/train.py
```
This will create `models/water_quality_model.pkl`.

### 2. Predict Water Quality
Use the prediction script to check if water is potable.
```bash
python3 src/predict.py --ph 7.2 --hardness 205 --solids 15000
```
(You can omit arguments to use default values for testing).

## Model Details
- **Algorithm**: Random Forest Classifier
- **Features**: pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity
- **Target**: Potability (0 = Not Potable, 1 = Potable)
