# 💧 SafeH2O - AI Water Quality Prediction System

SafeH2O is a modern, ML-powered web application that analyzes water sample parameters to predict potability. It features a **Premium Glassmorphism UI**, real-time AJAX predictions, and a robust Random Forest backend.

![Project Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Flask](https://img.shields.io/badge/Flask-2.0+-green)

## ✨ Features
- **🚀 Real-Time Analysis**: Instant predictions using a trained Random Forest model.
- **🎨 Premium UI/UX**: State-of-the-art "Glassmorphism" design with smooth animations.
- **📱 Responsive**: Works beautifully on desktop and mobile.
- **🧪 Demo Mode**: One-click "Demo Fill" to test safe/unsafe water scenarios instantly.
- **📊 Detailed Insights**: Returns potability status, confidence score, and actionable recommendations.

## 🛠️ Tech Stack
- **Frontend**: HTML5, CSS3 (Glassmorphism), JavaScript (Fetch API)
- **Backend**: Python (Flask)
- **ML Engine**: Scikit-Learn (Random Forest Classifier)
- **Data**: Water Potability Dataset (pH, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic Carbon, Trihalomethanes, Turbidity)

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/sakxhy/water_quality_project.git
    cd water_quality_project
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**:
    ```bash
    python app.py
    ```

4.  **Open in Browser**:
    Go to `http://127.0.0.1:5000`

## 🧠 Model Performance
The system uses a Random Forest Classifier evaluated on a 20% test set.
- **Accuracy**: ~57% (Note: This real-world dataset is challenging; the app reflects true model behavior).
- **Metric**: Optimized for Recall on the "Unsafe" class to fail-safe (warn users).

## 🌍 Deployment
This project is deployment-ready for **Render** or **PythonAnywhere**.
- `Procfile` included for Gunicorn support.
- API is CORS-enabled for flexible hosting.

## 📂 Project Structure
```bash
water_quality_project/
├── data/                  # Dataset (water_potability.csv)
├── models/                # Serialized ML Models (.pkl)
├── static/                # CSS & JS assets
├── templates/             # HTML templates
├── src/                   # Training & Processing scripts
├── app.py                 # Flask Application Entry Point
├── ml_integrated_website.html # Main UI File
└── requirements.txt       # Python Dependencies
```

---
*Created by [Sakshi](https://github.com/sakxhy)*
