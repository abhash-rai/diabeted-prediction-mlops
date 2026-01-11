import os
import pandas as pd
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from contextlib import asynccontextmanager

# INPUT SHCEMA FOR PREDICIION
class PatientData(BaseModel):
    age: int
    gender: str
    ethnicity: str
    education_level: str
    income_level: str
    employment_status: str
    smoking_status: str
    alcohol_consumption_per_week: float
    physical_activity_minutes_per_week: float
    diet_score: float
    sleep_hours_per_day: float
    screen_time_hours_per_day: float
    family_history_diabetes: int
    hypertension_history: int
    cardiovascular_history: int
    bmi: float
    waist_to_hip_ratio: float
    heart_rate: float
    hdl_cholesterol: float
    ldl_cholesterol: float
    triglycerides: float
    glucose_fasting: float
    glucose_postprandial: float
    insulin_level: float
    hba1c: float
    # Calculated features (if your pipeline expects them raw, include them)
    # If your pipeline calculates them, you might not need to pass them here.
    # For now, we accept them:
    mean_arterial_pressure: Optional[float] = None
    cholesterol_hdl_ratio: Optional[float] = None
    lifestyle_score: Optional[float] = None
    triglyceride_glucose_index: Optional[float] = None

# CONFIGURATION
os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"      # 5 seconds max per request
os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "1" # Only try once, don't wait
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "False"

# Keys
MLFLOW_URI = "http://mlflow:5000"
# MLFLOW_URI = "http://localhost:5000"
MODEL_NAME = "Diabetes_Voting_Ensemble"

# Global variable to hold the model
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        print("⚡ [Startup] Initializing MLflow connection...")
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = MlflowClient()

        # 1. Search for the newest version of the model
        # We filter by name and order by version_number descending
        # max_results=1 ensures we only get the absolute latest
        results = client.search_model_versions(
            filter_string=f"name='{MODEL_NAME}'",
            order_by=["version_number DESC"],
            max_results=1
        )
        
        if not results:
            print(f"❌ [Startup] No versions found for model '{MODEL_NAME}'")
            ml_models["voting_ensemble"] = None
            yield
            return

        # 2. Get details of the top result
        latest_version_info = results[0]
        target_version = latest_version_info.version
        
        print(f"🔍 [Startup] Identified Newest Version: {target_version}")

        # 3. Construct URI and Load
        # Standard format for specific versions: models:/<name>/<version>
        model_uri = f"models:/{MODEL_NAME}/{target_version}"
        
        print(f"📥 [Startup] Downloading model from: {model_uri}...")
        model = mlflow.sklearn.load_model(model_uri)
        ml_models["voting_ensemble"] = model
        
        print("✅ [Startup] Model loaded successfully!")
        
    except Exception as e:
        print(f"[Startup] FATAL ERROR: Could not load model. Details: {e}")
        ml_models["voting_ensemble"] = None
    
    yield
    
    ml_models.clear()
    print("[Shutdown] Model unloaded.")

app = FastAPI(title="Diabetes Prediction API", lifespan=lifespan)

@app.get("/health")
def health_check():
    """Simple check to see if API is running and model is loaded."""
    if ml_models.get("voting_ensemble") is None:
        return {"status": "unhealthy", "reason": "Model failed to load"}
    return {"status": "healthy", "model_alias": MODEL_ALIAS}

@app.post("/predict")
def predict_diabetes(patients: List[PatientData]):
    """
    Inference Endpoint. 
    Accepts a list of patient data, converts to DataFrame, and returns predictions.
    """
    model = ml_models.get("voting_ensemble")
    
    if not model:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check server logs.")

    try:
        input_data = [p.dict() for p in patients]
        df = pd.DataFrame(input_data)
        
        print(f"🔮 Generating predictions for {len(df)} records...")
        
        raw_predictions = model.predict(df)
    
        return {
            "batch_size": len(raw_predictions),
            "predictions": raw_predictions.tolist() # Convert numpy array to list for JSON
        }

    except Exception as e:
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")