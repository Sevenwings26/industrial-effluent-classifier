from fastapi import FastAPI, HTTPException
from schema import ChemicalSensorData
import joblib
import pandas as pd
# from ml_models import effluent_model.pkl, scaler.pkl
import os
import joblib
from pathlib import Path

# Get the directory where main.py is located
BASE_DIR = Path(__file__).resolve().parent


# MODEL_PATH = BASE_DIR.parent / "ml_models" / "effluent_classifier_v1.pkl"
MODEL_PATH = r"C:\Users\wings\sevenwings_inc\landmark_projects\level1\project1_effluet_classifier\app\ml_models\effluent_classifier.pkl"
SCALER_PATH = r"C:\Users\wings\sevenwings_inc\landmark_projects\level1\project1_effluet_classifier\app\ml_models\scaler.pkl"
# SCALER_PATH = BASE_DIR.parent / "ml_models" / "scaler.pkl"

# Load the production-ready assets
if not MODEL_PATH:
# if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Critical Error: Model not found at {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# 1. Initialize the Sevenwings API
app = FastAPI(title="Sevenwings Industrial Effluent Classifier")

@app.get("/")
def home():
    return {"status": "Sevenwings System Active", "project": "Industrial Effluent Classifier"}

@app.post("/predict")
def predict_effluent_quality(data: ChemicalSensorData):
    """
    POST endpoint that maps incoming sensor data to the schema 
    and returns a safety classification.
    """
    try:
        # The 'data' variable is already validated by Pydantic here
        input_df = pd.DataFrame([data.dict()])
        
        # 3. Ensure column order matches the training set
        column_order = [
            'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 
            'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity'
        ]

        input_df = input_df[column_order]
        
        # Scale and Predict
        scaled_data = scaler.transform(input_df)
        prediction = model.predict(scaled_data)
        probability = model.predict_proba(scaled_data)[0][1]

        # Industrial logic for safety
        status = "Safe" if prediction[0] == 1 else "Hazardous"
        
        return {
            "classification": status,
            "safety_probability": round(probability, 4),
            "sensor_summary": data.dict()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"System Error: {str(e)}")

        