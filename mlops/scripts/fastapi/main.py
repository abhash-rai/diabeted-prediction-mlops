import os
import json
import logging
import pandas as pd
import mlflow.sklearn
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException, Body
from fastapi.openapi.utils import get_openapi
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from contextlib import asynccontextmanager
from typing import List, Literal, Dict, Any, Tuple, Union
from pydantic import Field, create_model, ValidationError

class ReportRequest(BaseModel):
    filename: str
    html: str

# ==========================================
# 0. Configuration
# ==========================================
os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "False"

MLFLOW_TRACKING_URI = "http://mlflow:5000"
MODEL_NAME = "Diabetes_Voting_Ensemble"
PREPROCESSOR_NAME = "Diabetes_Preprocessor"
TARGET_ENCODER_NAME = "Diabetes_Target_Encoder"

PREDICTION_LOGS_DB_SETUP_COMPLTE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global Artifact Storage
ml_artifacts = {
    "model": None,
    "preprocessor": None,
    "target_encoder": None,
    "input_validator": None
}

# ==========================================
# 1. Utility Functions
# ==========================================
def get_db_engine():
    POSTGRES_USER = "admin"
    POSTGRES_PASSWORD = "admin"
    POSTGRES_HOST = "postgres"
    POSTGRES_PORT = "5432"
    POSTGRES_DB = "prediction_logs"
    DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    return create_engine(DATABASE_URL, future=True)

def setup_prediction_logs_tables():
    CREATE_TABLE_QUERY = """
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            
            -- The Prediction Result
            diabetes_stage VARCHAR(50) NOT NULL,

            -- Demographics
            age INTEGER NOT NULL,
            gender VARCHAR(50) NOT NULL,
            ethnicity VARCHAR(50) NOT NULL,
            education_level VARCHAR(50) NOT NULL,
            income_level VARCHAR(50) NOT NULL,
            employment_status VARCHAR(50) NOT NULL,
            age_category VARCHAR(50) NOT NULL,

            -- Lifestyle
            smoking_status VARCHAR(50) NOT NULL,
            alcohol_consumption_per_week INTEGER NOT NULL,
            physical_activity_minutes_per_week DOUBLE PRECISION NOT NULL,
            diet_score DOUBLE PRECISION NOT NULL,
            sleep_hours_per_day DOUBLE PRECISION NOT NULL,
            screen_time_hours_per_day DOUBLE PRECISION NOT NULL,
            lifestyle_score DOUBLE PRECISION NOT NULL,

            -- Medical History
            family_history_diabetes INTEGER NOT NULL,
            hypertension_history INTEGER NOT NULL,
            cardiovascular_history INTEGER NOT NULL,
            has_metabolic_syndrome INTEGER NOT NULL,

            -- Vitals & Measurements
            bmi DOUBLE PRECISION NOT NULL,
            bmi_category VARCHAR(50) NOT NULL,
            waist_to_hip_ratio DOUBLE PRECISION NOT NULL,
            heart_rate DOUBLE PRECISION NOT NULL,
            bp_category VARCHAR(50) NOT NULL,
            mean_arterial_pressure DOUBLE PRECISION NOT NULL,

            -- Lab Results
            hdl_cholesterol INTEGER NOT NULL,
            ldl_cholesterol INTEGER NOT NULL,
            cholesterol_hdl_ratio DOUBLE PRECISION NOT NULL,
            triglycerides INTEGER NOT NULL,
            glucose_fasting INTEGER NOT NULL,
            glucose_postprandial INTEGER NOT NULL,
            triglyceride_glucose_index DOUBLE PRECISION NOT NULL,
            insulin_level DOUBLE PRECISION NOT NULL,
            hba1c DOUBLE PRECISION NOT NULL
        );
    """
    engine = get_db_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text(CREATE_TABLE_QUERY))
            # Some older SQLAlchemy versions require explicit commit for DDL
            if hasattr(conn, 'commit'):
                conn.commit()
        print(f"Database initialized successfully.")
    except Exception as e:
        print(f"Database initialization failed: {e}")

def save_log_to_db(input_data: dict, prediction_result: str):
    columns = list(input_data.keys()) + ["diabetes_stage"]
    values_placeholder = ", ".join([f":{col}" for col in columns])
    columns_str = ", ".join(columns)
    
    sql = f"INSERT INTO prediction_logs ({columns_str}) VALUES ({values_placeholder})"
    
    data_to_insert = input_data.copy()
    data_to_insert["diabetes_stage"] = prediction_result
    
    engine = get_db_engine()
    try:
        with engine.connect() as conn:
            conn.execute(text(sql), data_to_insert)
            if hasattr(conn, 'commit'):
                conn.commit()
    except Exception as e:
        print(f"Failed to log prediction to DB: {e}")

def get_latest_version_details(client: MlflowClient, model_name: str) -> Tuple[int, str]:
    results = client.search_model_versions(
        filter_string=f"name='{model_name}'",
        order_by=["version_number DESC"],
        max_results=1
    )
    if not results:
        raise RuntimeError(f"No versions found for model: {model_name}")
    return int(results[0].version), results[0].run_id

def load_schema_from_run(run_id: str) -> dict:
    schema_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="feature_schema.json")
    with open(schema_path, 'r') as f:
        return json.load(f)

def build_input_model(schema: dict):
    """Dynamically builds Pydantic model from JSON schema."""
    fields = {}
    for col, rules in schema.items():
        required = rules.get("required", False)
        
        if rules["type"] == "numeric":
            field_type = float
            default = ... if required else None
            fields[col] = (
                Union[float, int, None] if not required else Union[float, int], 
                Field(
                    default, 
                    # ge=rules.get("min"), 
                    # le=rules.get("max"), 
                    description=f"Numeric: {col}"
                )
            )
        elif rules["type"] == "categorical":
            allowed = tuple(rules.get("allowed_values", []))
            field_type = Literal[allowed] if allowed else str
            default = ... if required else None
            fields[col] = (
                Union[field_type, None] if not required else field_type, 
                Field(default, description=f"Categorical: {col}")
            )
        else:
            fields[col] = (Any, Field(None))
    
    # Return a named model so OpenAPI can reference it
    return create_model("DynamicPatientData", **fields)

# ==========================================
# 2. Loader & Lifecycle
# ==========================================
def load_ml_resources():
    logger.info("Connecting to MLflow...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    # 1. Preprocessor & Schema
    prep_ver, prep_run_id = get_latest_version_details(client, PREPROCESSOR_NAME)
    logger.info(f"Loading {PREPROCESSOR_NAME} (v{prep_ver})")
    preprocessor = mlflow.sklearn.load_model(f"models:/{PREPROCESSOR_NAME}/{prep_ver}")
    
    schema = load_schema_from_run(prep_run_id)
    
    # PRINT SCHEMA ONCE
    print("\n" + "="*40)
    print("      LOADED FEATURE SCHEMA")
    print("="*40)
    print(json.dumps(schema, indent=2))
    print("="*40 + "\n")

    input_validator = build_input_model(schema)
    logger.info("Dynamic Input Schema built successfully.")

    # 2. Target Encoder
    enc_ver, _ = get_latest_version_details(client, TARGET_ENCODER_NAME)
    logger.info(f"Loading {TARGET_ENCODER_NAME} (v{enc_ver})")
    target_encoder = mlflow.sklearn.load_model(f"models:/{TARGET_ENCODER_NAME}/{enc_ver}")

    # 3. Model
    model_ver, _ = get_latest_version_details(client, MODEL_NAME)
    logger.info(f"Loading {MODEL_NAME} (v{model_ver})")
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{model_ver}")

    return {
        "preprocessor": preprocessor,
        "target_encoder": target_encoder,
        "model": model,
        "input_validator": input_validator
    }

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        resources = load_ml_resources()
        ml_artifacts.update(resources)
        yield
    except Exception as e:
        logger.critical(f"Startup failed: {e}")
        yield
    finally:
        ml_artifacts.clear()
        logger.info("Shutdown complete.")

app = FastAPI(title="Diabetes Prediction API", lifespan=lifespan)

script_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(script_dir, "static")

if not os.path.exists(static_dir):
    raise RuntimeError(f"Static directory not found at: {static_dir}")

app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ==========================================
# 3. OpenAPI Schema Override (The Fix)
# ==========================================
def custom_openapi():
    """
    Manually injects the dynamic Pydantic schema into the OpenAPI definition
    so it appears correctly in Swagger UI.
    """
    if app.openapi_schema:
        return app.openapi_schema

    # 1. Generate the base schema from routes
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        routes=app.routes,
    )

    # 2. If our model is loaded, inject it
    dynamic_model = ml_artifacts.get("input_validator")
    
    if dynamic_model:
        # Get the JSON schema of the dynamic model
        # Note: model_json_schema() is for Pydantic v2. Use .schema() for v1.
        try:
            model_schema = dynamic_model.model_json_schema()
        except AttributeError:
            model_schema = dynamic_model.schema()

        # Add to components
        openapi_schema.setdefault("components", {}).setdefault("schemas", {})
        openapi_schema["components"]["schemas"]["DynamicPatientData"] = model_schema

        # 3. Update the Paths to reference this new schema
        # Update /predict/single
        if "/predict/single" in openapi_schema["paths"]:
            try:
                content = openapi_schema["paths"]["/predict/single"]["post"]["requestBody"]["content"]["application/json"]
                content["schema"] = {"$ref": "#/components/schemas/DynamicPatientData"}
            except KeyError:
                pass

        # Update /predict/batch
        if "/predict/batch" in openapi_schema["paths"]:
            try:
                content = openapi_schema["paths"]["/predict/batch"]["post"]["requestBody"]["content"]["application/json"]
                content["schema"] = {
                    "type": "array",
                    "items": {"$ref": "#/components/schemas/DynamicPatientData"}
                }
            except KeyError:
                pass

    app.openapi_schema = openapi_schema
    return app.openapi_schema

# Assign the custom function to the app
app.openapi = custom_openapi

# ==========================================
# 4. Core Inference Logic
# ==========================================
def run_inference(data_list: List[Dict[str, Any]]) -> List[str]:
    Validator = ml_artifacts["input_validator"]
    preprocessor = ml_artifacts["preprocessor"]
    model = ml_artifacts["model"]
    target_encoder = ml_artifacts["target_encoder"]

    if not Validator:
        try:
            resources = load_ml_resources()
        except:
            raise HTTPException(status_code=503, detail="System not ready")
        ml_artifacts.update(resources)
        Validator = ml_artifacts["input_validator"]
        preprocessor = ml_artifacts["preprocessor"]
        model = ml_artifacts["model"]
        target_encoder = ml_artifacts["target_encoder"]
        if not Validator:
            raise HTTPException(status_code=503, detail="System not ready")

    # 1. Validate
    try:
        # Validate data against the dynamic schema
        validated_objs = [Validator(**item) for item in data_list]
        validated_data = [obj.dict() for obj in validated_objs]
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors())

    # 2. Preprocess
    try:
        df = pd.DataFrame(validated_data)
        X_processed = preprocessor.transform(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Preprocessing failed: {str(e)}")

    # 3. Predict & Decode
    try:
        y_pred = model.predict(X_processed)
        y_decoded = target_encoder.inverse_transform(y_pred)
        return y_decoded.tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# ==========================================
# 5. Endpoints
# ==========================================
@app.get("/")
async def read_root():
    return FileResponse(os.path.join(static_dir, "index.html"))

@app.get("/health")
def health():
    ready = all(v is not None for v in ml_artifacts.values())
    return {"status": "healthy" if ready else "loading"}

@app.post("/predict/single")
def predict_single(payload: Dict[str, Any] = Body(...)):
    """
    Predict for a single patient. 
    (Schema will be populated in Swagger UI after model loads).
    """
    global PREDICTION_LOGS_DB_SETUP_COMPLTE

    if not PREDICTION_LOGS_DB_SETUP_COMPLTE:
        setup_prediction_logs_tables()

    results = run_inference([payload])

    save_log_to_db(payload, results[0])

    return {"prediction": results[0]}

# @app.post("/predict/batch")
# def predict_batch(payload: List[Dict[str, Any]] = Body(...)):
#     """
#     Predict for multiple patients.
#     """
#     results = run_inference(payload)
#     return {"batch_size": len(results), "predictions": results}

@app.post("/save-report")
def save_report(req: ReportRequest):
    out_path = os.path.join("static", req.filename)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(req.html)

    return {"msg": "saved", "path": f"/static/{req.filename}"}

@app.get("/monitoring", response_class=HTMLResponse)
async def get_monitoring_report():
    """
    Serves the Evidently AI Drift Report.
    """
    # Use absolute path for safety, or relative if you are sure of the working dir
    report_path = os.path.join("static", "diabetes_drift_report.html")
    
    if os.path.exists(report_path):
        return FileResponse(report_path)
    
    # Fallback if the monitor script hasn't run yet
    return """
    <html>
        <head>
            <title>Status: Pending</title>
            <style>
                body { font-family: sans-serif; text-align: center; padding-top: 50px; background-color: #f8f9fa; }
                .card { background: white; padding: 40px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); display: inline-block; }
                h1 { color: #6c757d; }
            </style>
        </head>
        <body>
            <div class="card">
                <h1>📉 No Report Found</h1>
                <p>The monitoring service has not generated a drift report yet.</p>
                <p>Please wait for the scheduled job to run or trigger it manually.</p>
            </div>
        </body>
    </html>
    """