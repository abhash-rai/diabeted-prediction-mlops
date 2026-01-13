from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

def evidently_ai():
	import os
	import urllib.parse 
	import numpy as np
	import pandas as pd 
	from minio import Minio
	from sqlalchemy import create_engine, text, exc

	required_columns = [
	    # 'diabetes_stage', # Target
	    'age',
	    'gender',
	    'ethnicity',
	    'education_level',
	    'income_level',
	    'employment_status',
	    'age_category',
	    'smoking_status',
	    'alcohol_consumption_per_week',
	    'physical_activity_minutes_per_week',
	    'diet_score',
	    'sleep_hours_per_day',
	    'screen_time_hours_per_day',
	    'lifestyle_score',
	    'family_history_diabetes',
	    'hypertension_history',
	    'cardiovascular_history',
	    'has_metabolic_syndrome',
	    'bmi',
	    'bmi_category',
	    'waist_to_hip_ratio',
	    'heart_rate',
	    'bp_category',
	    'mean_arterial_pressure',
	    'hdl_cholesterol',
	    'ldl_cholesterol',
	    'cholesterol_hdl_ratio',
	    'triglycerides',
	    'glucose_fasting',
	    'glucose_postprandial',
	    'triglyceride_glucose_index',
	    'insulin_level',
	    'hba1c'
	]

	def get_db_engine():
	    POSTGRES_USER = "admin"
	    POSTGRES_PASSWORD = "admin"
	    POSTGRES_HOST = "postgres"
	    POSTGRES_PORT = "5432"
	    POSTGRES_DB = "prediction_logs"
	    DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
	    return create_engine(DATABASE_URL, future=True)

	def get_current_data(limit=1000):
	    """
	    Fetches the latest N records from the prediction_logs table.
	    """    
	    try:
	        engine = get_db_engine()
	        
	        query = f"""
	        SELECT * FROM prediction_logs 
	        ORDER BY created_at DESC 
	        LIMIT {limit}
	        """
	        
	        with engine.connect() as connection:
	            # 1. Execute the raw query
	            result = connection.execute(text(query))
	            
	            # 2. Get Column Names (Keys)
	            columns = result.keys()
	            
	            # 3. Get All Rows (Data)
	            rows = result.fetchall()
	            
	            # 4. Manually construct the DataFrame
	            df = pd.DataFrame(rows, columns=columns)
	        
	        return df

	    except Exception as e:
	        print(f"Connection failed: {e}")
	        return pd.DataFrame()

	def get_mariadb_engine():
	    mariadb_host = "mariadb-columnstore"
	    mariadb_port = 3306
	    mariadb_user = "datawarehouseuser"
	    mariadb_password = urllib.parse.quote_plus("Zq2!nL9#mR5*xV")
	    mariadb_database = "datawarehouse"

	    connection_string = (
	        f"mysql+pymysql://{mariadb_user}:{mariadb_password}@"
	        f"{mariadb_host}:{mariadb_port}/{mariadb_database}"
	    )

	    try:
	        engine = create_engine(
	            connection_string,
	            execution_options={"isolation_level": "AUTOCOMMIT"}
	        )
	        return engine
	    except exc.SQLAlchemyError as e:
	        print(f"ERROR: Could not create SQLAlchemy engine: {e}")
	        raise e

	def fetch_ds_unified_mart(limit=1000):
	    engine = get_mariadb_engine()
	    query = text("SELECT * FROM Mart_DataScience_Unified LIMIT :limit")
	    
	    with engine.connect() as conn:
	        result = conn.execute(query, {"limit": int(limit)})
	        df = pd.DataFrame(result.fetchall(), columns=result.keys())
	        
	    return df

	df_current = get_current_data(limit=1000)
	df_current = df_current[required_columns]
	print(f"Successfully retrieved Current Data {len(df_current)} rows.")

	df_reference = fetch_ds_unified_mart(limit=100000000)
	print(f"Successfully retrieved Reference Data {len(df_reference)} rows.")

	# Feture Enginnering required columns
	df_reference['mean_arterial_pressure'] = (df_reference['systolic_bp'] + 2 * df_reference['diastolic_bp']) / 3

	df_reference['cholesterol_hdl_ratio'] = df_reference['cholesterol_total'] / df_reference['hdl_cholesterol']

	df_reference['lifestyle_score'] = (
	    (df_reference['diet_score'] / 10) + 
	    (df_reference['physical_activity_minutes_per_week'] / 300) + 
	    (df_reference['sleep_hours_per_day'] / 8)
	) / 3

	df_reference['triglyceride_glucose_index'] = np.log(df_reference['triglycerides'] * df_reference['glucose_fasting'] / 2)

	# filtering columns
	df_reference = df_reference[required_columns]

	from evidently import Report, DataDefinition, Dataset
	from evidently.presets import DataDriftPreset

	data_def = DataDefinition(
	    numerical_columns=[
	        'age', 'alcohol_consumption_per_week', 'physical_activity_minutes_per_week',
	        'diet_score', 'sleep_hours_per_day', 'screen_time_hours_per_day',
	        'lifestyle_score', 'bmi', 'waist_to_hip_ratio', 'heart_rate',
	        'mean_arterial_pressure', 'hdl_cholesterol', 'ldl_cholesterol',
	        'cholesterol_hdl_ratio', 'triglycerides', 'glucose_fasting',
	        'glucose_postprandial', 'triglyceride_glucose_index', 'insulin_level', 'hba1c',
	        'family_history_diabetes', 'hypertension_history', 
	        'cardiovascular_history', 'has_metabolic_syndrome' 
	       ],
	    categorical_columns=[
	        'gender', 'ethnicity', 'education_level', 'income_level', 
	        'employment_status', 'age_category', 'smoking_status', 
	        'bp_category', 'bmi_category'
	    ],
	)

	ref_dataset = Dataset.from_pandas(df_reference, data_definition=data_def)
	curr_dataset = Dataset.from_pandas(df_current, data_definition=data_def)

	report = Report(metrics=[DataDriftPreset()])

	print("Calculating drift metrics...")
	eval_result = report.run(ref_dataset, curr_dataset)

	import requests
	url = "http://fastapi-server:8000/save-report"
	html_str = eval_result.get_html_str(as_iframe=False)
	data = {
	    "filename": "diabetes_drift_report.html",
	    "html": html_str
	}
	resp = requests.post(url, json=data)

	print(f"Report generated and sent to server successfully. Server response:", resp.status_code, resp.json())

default_args = {
    "owner": "Abhash Rai",
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id='evidently_pipeline',
    default_args=default_args,
    description="Pipiline to get current and refernce data to generate and send report to server",
    tags=['evidently', 'monitoring'],
    start_date=datetime(2025, 5, 24),
    schedule="0 0 */3 * *",
    catchup=False,
) as dag:
    
    task_model_monitoring = PythonOperator(
        task_id='evidently_ai',
        python_callable=evidently_ai,
    )

    task_model_monitoring
