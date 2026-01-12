import os
import json
import redis
import urllib.parse 
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from io import BytesIO

from minio import Minio
from datetime import datetime, timedelta
from sqlalchemy import create_engine, text, exc 

from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator

redis_data_key_name = 'raw_diabetes_data'
redis_transformed_data_key_name = 'transformed_diabetes_data'
redis_raw_df_row_number_key_name = 'raw_df_row_number'
redis_raw_df_column_number_key_name = 'raw_df_column_number'
redis_feature_engineered_columns_key_name = 'transformed_df_feature_engineered_columns'
x_train_key_name = 'X_train_processed'
y_train_key_name = 'y_train'
x_test_key_name = 'X_test_processed'
y_test_key_name = 'y_test'
mlflow_model_run_id_key_name = 'model_development_mlflow_run_id' 

def get_minio_client() -> Minio:
    minio_address = "minio:9000"
    minio_user = "minioadmin"
    minio_password = "minioadmin"
    return Minio(minio_address, minio_user, minio_password, secure=False)
    
def get_redis_conn() -> redis.Redis:
    redis_address = "redis"
    redis_port = 6379
    return redis.Redis(host=redis_address, port=redis_port, decode_responses=False)

def get_mariadb_engine():
    mariadb_host = "mariadb-columnstore"
    mariadb_port = 3306
    mariadb_user = "datawarehouseuser"
    # This line was causing the NameError because urllib wasn't imported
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
    
def extract_data():
    
    minio_client = get_minio_client()
    minio_bucket = "diabetes-raw"
    minio_object = "diabetes_dataset.csv"

    try:
        response = minio_client.get_object(minio_bucket, minio_object)
        df = pd.read_csv(response)
        print('Read data from minio:')
        print(df)
    finally:
        response.close()
        response.release_conn()

    redis_conn = get_redis_conn()
    try:
        
        redis_conn.set(redis_raw_df_row_number_key_name, df.shape[0])
        print(f'Data rows number {df.shape[0]} stored in redis...')
        
        redis_conn.set(redis_raw_df_column_number_key_name, df.shape[1])
        print(f'Data column number {df.shape[1]} stored in redis...')
        
        table = pa.Table.from_pandas(df) 
        output_stream = pa.BufferOutputStream() 
        pq.write_table(table, output_stream) 
        serialized_data = output_stream.getvalue().to_pybytes() 
        redis_conn.set(redis_data_key_name, serialized_data) 
        print('Raw data stored in redis...')
    finally:
        redis_conn.close()

def great_expectation_post_extraction_validation():
    import great_expectations as gx
    
    numerical_columns_expectations = {
        "systolic_bp": { "min_value": 50, "max_value": 300, "notes": "Sensor Check: BP values must be within survival range."},
        "diastolic_bp": { "min_value": 30, "max_value": 200, "notes": "Survival Range: <30 or >200 usually implies sensor error or critical state."},
        "age": { "min_value": 0, "max_value": 130, "notes": "Sanity Check: Age must be biologically possible."},
        "hba1c": { "min_value": 2.0, "max_value": 20.0, "notes": r"Sensor Check: HbA1c values outside 2-20% suggest lab data corruption."},
        "bmi": { "min_value": 10.0, "max_value": 80.0, "notes": "Sanity Check: BMI < 10 or > 80 is likely a data entry error."},
        "heart_rate": { "min_value": 30, "max_value": 220, "notes": "Sanity Check: Heart rate outside 30-220 is physiologically impossible."},
        "alcohol_consumption_per_week": { "min_value": 0, "max_value": 200, "notes": "Sanity Check: Cannot be negative. Max 200 allows for extreme outliers."},
        "physical_activity_minutes_per_week": { "min_value": 0, "max_value": 10080, "notes": "Sanity Check: Constrained by the number of minutes in a week."},
        "diet_score": { "min_value": 0, "max_value": 10, "notes": "Data Contract: Score is strictly bounded 0-10."},
        "sleep_hours_per_day": { "min_value": 0, "max_value": 24, "notes": "Sanity Check: Constrained by hours in a day."},
        "screen_time_hours_per_day": { "min_value": 0, "max_value": 24, "notes": "Sanity Check: Constrained by hours in a day."},
        "waist_to_hip_ratio": { "min_value": 0.3, "max_value": 3.0, "notes": "Biological Limit: Ratios outside 0.3-3.0 indicate measurement error."},
        "cholesterol_total": { "min_value": 50, "max_value": 2000, "notes": "Biological Limit: Allows for rare genetic Hypercholesterolemia."},
        "hdl_cholesterol": { "min_value": 5, "max_value": 200, "notes": "Biological Limit: Extremely low/high values suggest lab error."},
        "ldl_cholesterol": { "min_value": 10, "max_value": 1000, "notes": "Biological Limit: Broad range to catch genetic outliers."},
        "triglycerides": { "min_value": 10, "max_value": 5000, "notes": "Biological Limit: Triglycerides can spike massively (chylomicronemia)."},
        "glucose_fasting": { "min_value": 20, "max_value": 2000, "notes": "Survival Range: Values outside 20-2000 are incompatible with life."},
        "glucose_postprandial": { "min_value": 20, "max_value": 2000, "notes": "Survival Range: Values outside 20-2000 are incompatible with life."},
        "insulin_level": { "min_value": 0, "max_value": 500, "notes": "Biological Limit: >500 implies insulinoma or lab error."},
    }

    expectations = [
        gx.expectations.ExpectTableColumnsToMatchOrderedList(
            column_list = [ 'age', 'gender', 'ethnicity', 'education_level', 'income_level',
                            'employment_status', 'smoking_status', 'alcohol_consumption_per_week',
                            'physical_activity_minutes_per_week', 'diet_score',
                            'sleep_hours_per_day', 'screen_time_hours_per_day',
                            'family_history_diabetes', 'hypertension_history',
                            'cardiovascular_history', 'bmi', 'waist_to_hip_ratio', 'systolic_bp',
                            'diastolic_bp', 'heart_rate', 'cholesterol_total', 'hdl_cholesterol',
                            'ldl_cholesterol', 'triglycerides', 'glucose_fasting',
                            'glucose_postprandial', 'insulin_level', 'hba1c', 'diabetes_risk_score',
                            'diabetes_stage', 'diagnosed_diabetes']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'diabetes_stage',
            value_set = ['Type 2', 'No Diabetes', 'Pre-Diabetes', 'Gestational', 'Type 1']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'diagnosed_diabetes',
            value_set = [0, 1]
        ),
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="diabetes_risk_score",
            min_value=0,
            max_value=100,
            meta={"notes": "Assumption: Score is percentage-based or capped at 100."}
        ),
    ] + [
        gx.expectations.ExpectColumnValuesToNotBeNull(
            column=col, 
            meta={"notes": "Target features should not be null."}
        ) for col in ["diabetes_risk_score", "diabetes_stage", "diagnosed_diabetes"]
    ] + [
        gx.expectations.ExpectColumnValuesToBeInSet(
            column=col, 
            value_set = [0, 1]
        ) for col in ["family_history_diabetes", "hypertension_history", "cardiovascular_history"]
    ] + [
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'gender',
            value_set = ['Male', 'Female', 'Other']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'ethnicity',
            value_set = ['Asian', 'White', 'Hispanic', 'Black', 'Other']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'education_level',
            value_set = ['Highschool', 'Graduate', 'Postgraduate', 'No formal']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'income_level',
            value_set = ['Lower-Middle', 'Middle', 'Low', 'Upper-Middle', 'High']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'employment_status',
            value_set = ['Employed', 'Unemployed', 'Retired', 'Student']
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column = 'smoking_status',
            value_set = ['Never', 'Former', 'Current']
        ),
    ] + [
        gx.expectations.ExpectColumnPairValuesAToBeGreaterThanB(
            column_A="systolic_bp",
            column_B="diastolic_bp",
            mostly=0.99, # Allow up to 1% errors
            meta={"notes": "Physiological Law: Systolic must exceed Diastolic."}
        )
    ] + [
        gx.expectations.ExpectColumnValuesToBeBetween(
            column=column_name,
            min_value=data["min_value"], 
            max_value=data["max_value"],
            meta={"notes": data["notes"]}
        ) for column_name, data in numerical_columns_expectations.items()
    ]

    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(redis_data_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        df = retrieved_table.to_pandas()
    finally:
        redis_conn.close()
        
    context = gx.get_context()
    # context = gx.get_context(project_root_dir="./gx") # for saving locally

    data_source_name = "diabetes_pandas_datasource"
    data_asset_name = "diabetes_data"
    batch_definition_name = "diabetes_batch"
    suite_name = "diabetes_expectation_suite"
    validation_name = "diabetes_validation"
    checkpoint_name = "diabetes_checkpoint"

    data_source = context.data_sources.add_pandas(name=data_source_name)
    data_asset = data_source.add_dataframe_asset(name=data_asset_name)
    batch_definition = data_asset.add_batch_definition_whole_dataframe(batch_definition_name)

    suite = context.suites.add(gx.ExpectationSuite(name=suite_name))

    for expectation in expectations:
        suite.add_expectation(expectation)

    context.suites.add_or_update(suite) # saving suite
    # print(f"Suite '{suite_name}' created and saved!")

    validation_def = gx.ValidationDefinition(
        name=validation_name,
        data=batch_definition,
        suite=suite
    )

    context.validation_definitions.add(validation_def)
    # print(f"ValidationDefinition added to context")

    checkpoint = gx.Checkpoint(
        name=checkpoint_name,
        validation_definitions=[validation_def]
    )

    context.checkpoints.add(checkpoint)
    # print(f"Checkpoint '{checkpoint_name}' created and saved!")

    # checkpoint_name = "diabetes_post_extraction_checkpoint"
    # checkpoint = context.checkpoints.get(checkpoint_name)

    checkpoint_validation_results = checkpoint.run(
        batch_parameters={"dataframe": df}
    )
        
    for validation_results in checkpoint_validation_results.run_results.values():
        print("\n" + "="*120)
        print("VALIDATION RESULTS")
        print("="*120)
        if checkpoint_validation_results.success:
            print("✅ All expectations passed!")
        else:
            print("❌ Some expectations failed!")
        print(f"Statistics: {validation_results.statistics}")

        print("\n📋 Detailed Expectation Results:\n")
        for idx, result in enumerate(validation_results.results, 1):
            expectation_type = result.expectation_config.type
            kwargs = result.expectation_config.kwargs
            success = result.success
            
            print(f"🔹 Expectation {idx}: {expectation_type}")
            print(f"\t➤ Kwargs: {kwargs}")
            print(f"\t✅ Success: {success}")
            
            if not success:
                if hasattr(result, 'result') and result.result:
                    unexpected = result.result.get("unexpected_list", None)
                    if unexpected:
                        print(f"\t⚠️ Unexpected values: {unexpected}")
                    elif "unexpected_percent" in result.result:
                        print(f"\t⚠️ Unexpected %: {result.result['unexpected_percent']:.2f}%")
                    elif "element_count" in result.result:
                        print(f"\t⚠️ Details: {result.result}")
            print("-" * 120)

        print("\n" + "="*120)
        print("VALIDATION COMPLETE")
        print("="*120)

    if not checkpoint_validation_results.success:
        raise AirflowException(f"Great Expectations validation failed for checkpoint '{checkpoint_name}'.\n")

def transform_data():

    def classify_undiagnosed_diabetes(df) -> int:
        """
        Identifies 'Hidden Risk' patients who are biologically diabetic but
        have not been formally diagnosed in the records.
        
        Criteria: 
        - Diagnosed = 0
        - AND (HbA1c >= 6.5% OR Fasting Glucose >= 126 mg/dL)
        """
        is_biologically_diabetic = (df['hba1c'] >= 6.5) | (df['glucose_fasting'] >= 126)
        is_undiagnosed = (df['diagnosed_diabetes'] == 0) & is_biologically_diabetic    
        return is_undiagnosed.astype(int)

    def assess_metabolic_syndrome(df) -> int:
        """
        Flags patients with Metabolic Syndrome, a cluster of conditions increasing 
        heart disease/stroke risk. Requires 3 of 5 risk factors.
        
        Criteria (Must have >= 3):
        1. Abdominal Obesity: Waist-to-Hip Ratio > 0.90 (Men), > 0.85 (Women)
            (Used as proxy for Waist Circumference since WC is missing)
        2. Triglycerides: >= 150 mg/dL
        3. HDL Cholesterol: < 40 mg/dL (Men), < 50 mg/dL (Women)
        4. Blood Pressure: >= 130/85 mmHg
        5. Fasting Glucose: >= 100 mg/dL
        """
        risk_obesity = (
            ((df['gender'] == 'Male') & (df['waist_to_hip_ratio'] > 0.90)) | 
            ((df['gender'] == 'Female') & (df['waist_to_hip_ratio'] > 0.85))
        ).astype(int)
        risk_triglycerides = (df['triglycerides'] >= 150).astype(int)
        
        risk_hdl = (
            ((df['gender'] == 'Male') & (df['hdl_cholesterol'] < 40)) | 
            ((df['gender'] == 'Female') & (df['hdl_cholesterol'] < 50))
        ).astype(int)
        risk_bp = ((df['systolic_bp'] >= 130) | (df['diastolic_bp'] >= 85)).astype(int)
        
        risk_glucose = (df['glucose_fasting'] >= 100).astype(int)
        
        total_risk_factors = risk_obesity + risk_triglycerides + risk_hdl + risk_bp + risk_glucose
        
        return (total_risk_factors >= 3).astype(int)

    def categorize_blood_pressure(row) -> str:
        """
        Standardizes BP into clinical categories.    
        """
        sys = row['systolic_bp']
        dia = row['diastolic_bp']
        
        if sys < 120 and dia < 80:
            return 'Normal'
        elif 120 <= sys <= 129 and dia < 80:
            return 'Elevated'
        elif (130 <= sys <= 139) or (80 <= dia <= 89):
            return 'Hypertension Stage 1'
        elif sys >= 140 or dia >= 90:
            return 'Hypertension Stage 2'
        else:
            return 'Unclassified'

    def categorize_bmi(bmi) -> str:
        """
        WHO BMI Classification:
        < 18.5: Underweight
        18.5-24.9: Normal weight
        25.0-29.9: Overweight (Pre-obese)
        30.0-34.9: Obesity Class I
        35.0-39.9: Obesity Class II
        ≥ 40: Obesity Class III (Morbid)
        """
        if bmi < 18.5:
            return 'Underweight'
        elif bmi < 25:
            return 'Normal'
        elif bmi < 30:
            return 'Overweight'
        elif bmi < 35:
            return 'Obese Class I'
        elif bmi < 40:
            return 'Obese Class II'
        else:
            return 'Obese Class III'
        
    def categorize_age(age):
        """Based on epidemiological age groups"""
        if age < 30:
            return 'Young Adult'      # 18-29
        elif age < 45:
            return 'Early Middle Age' # 30-44
        elif age < 60:
            return 'Late Middle Age'  # 45-59
        elif age < 75:
            return 'Young Senior'     # 60-74
        else:
            return 'Elderly'          # 75+
            
    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(redis_data_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        df = retrieved_table.to_pandas()
    finally:
        redis_conn.close()

    '''Sanitization first - filtering'''
    # filter Systolic < Diastolic) or negative numbers or other absurd values
    mask_bad_bp = (df['systolic_bp'] <= df['diastolic_bp']) | (df['systolic_bp'] < 0)
    quarantine_df = df[mask_bad_bp]
    if not quarantine_df.empty:
        print(f"WARNING: Quarantining {len(quarantine_df)} rows due to invalid BP.")
    df = df[~mask_bad_bp]
    
    '''Feature Engineering - beneficial for users'''
    # Gap in Care metric - Target: Clinical Ops
    df['flag_undiagnosed_diabetes'] = classify_undiagnosed_diabetes(df)

    # Comorbidity Risk metric - Target: Data Scientists
    df['has_metabolic_syndrome'] = assess_metabolic_syndrome(df)

    # Clinical Status metric - Target: Analysts
    df['bp_category'] = df.apply(categorize_blood_pressure, axis=1)

    # Obesity Classification - Target: Business Strategy
    df['bmi_category'] = df['bmi'].apply(categorize_bmi)

    # Demographics Grouping - Target: Research
    df['age_category'] = df['age'].apply(categorize_age)

    feature_engineered_columns = ['flag_undiagnosed_diabetes', 'has_metabolic_syndrome', 'bp_category', 'bmi_category', 'age_category']
    
    redis_conn = get_redis_conn()
    try:
        
        redis_conn.set(redis_feature_engineered_columns_key_name, json.dumps(feature_engineered_columns))
        print(f'Feature engineered columns names {feature_engineered_columns} stored in redis...')
    
        table = pa.Table.from_pandas(df) 
        output_stream = pa.BufferOutputStream() 
        pq.write_table(table, output_stream) 
        serialized_data = output_stream.getvalue().to_pybytes() 
        redis_conn.set(redis_transformed_data_key_name, serialized_data) 
        print('Transformed data stored in redis...')
    finally:
        redis_conn.close()

def great_expectation_post_transformation_validation():
    
    import great_expectations as gx

    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(redis_transformed_data_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        df = retrieved_table.to_pandas()
        
        raw_df_columns_value_bytes = redis_conn.get(redis_raw_df_column_number_key_name) 
        raw_df_columns = int(raw_df_columns_value_bytes.decode('utf-8'))
        
        feature_engineered_columns_json = redis_conn.get(redis_feature_engineered_columns_key_name) 
        feature_engineered_columns = json.loads(feature_engineered_columns_json.decode('utf-8'))
    finally:
        redis_conn.close()
        
    expectations = [
        gx.expectations.ExpectTableColumnCountToEqual(
            value = raw_df_columns+len(feature_engineered_columns),
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="flag_undiagnosed_diabetes",
            value_set=[0, 1],
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="has_metabolic_syndrome",
            value_set=[0, 1],
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="bp_category",
            value_set=["Normal", "Elevated", "Hypertension Stage 1", "Hypertension Stage 2", "Unclassified"],
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="bmi_category",
            value_set=["Underweight", "Normal", "Overweight", "Obese Class I", "Obese Class II", "Obese Class III"],
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="age_category",
            value_set=["Young Adult", "Early Middle Age", "Late Middle Age", "Young Senior", "Elderly"],
        ),
    ] + [
        gx.expectations.ExpectColumnValuesToNotBeNull(
            column=col, 
            meta={"notes": "Engineered features should not be null."}
        ) for col in feature_engineered_columns
    ] + [
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="flag_undiagnosed_diabetes",
            value_set=[0],
            condition_parser="pandas",
            row_condition="diagnosed_diabetes == 1",
            meta={"notes": "Logic Check: Diagnosed patients cannot be flagged as undiagnosed."}
        ),
        gx.expectations.ExpectColumnPairValuesAToBeGreaterThanB(
            column_A="systolic_bp",
            column_B="diastolic_bp",
            or_equal=False,
            # mostly=1.0 is default
            meta={"notes": "Clean Data: Must be 100% valid. Bad rows should have been filtered."}
        )
    ]

    context = gx.get_context()
    # context = gx.get_context(project_root_dir="./gx") # for saving locally

    data_source_name = "diabetes_pandas_datasource"
    data_asset_name = "diabetes_data"
    batch_definition_name = "diabetes_batch"
    suite_name = "diabetes_expectation_suite"
    validation_name = "diabetes_validation"
    checkpoint_name = "diabetes_checkpoint"

    data_source = context.data_sources.add_pandas(name=data_source_name)
    data_asset = data_source.add_dataframe_asset(name=data_asset_name)
    batch_definition = data_asset.add_batch_definition_whole_dataframe(batch_definition_name)

    suite = context.suites.add(gx.ExpectationSuite(name=suite_name))

    for expectation in expectations:
        suite.add_expectation(expectation)

    context.suites.add_or_update(suite) # saving suite
    # print(f"Suite '{suite_name}' created and saved!")

    validation_def = gx.ValidationDefinition(
        name=validation_name,
        data=batch_definition,
        suite=suite
    )

    context.validation_definitions.add(validation_def)
    # print(f"ValidationDefinition added to context")

    checkpoint = gx.Checkpoint(
        name=checkpoint_name,
        validation_definitions=[validation_def]
    )

    context.checkpoints.add(checkpoint)
    # print(f"Checkpoint '{checkpoint_name}' created and saved!")

    # checkpoint_name = "diabetes_post_transformation_checkpoint"
    # checkpoint = context.checkpoints.get(checkpoint_name)

    checkpoint_validation_results = checkpoint.run(
        batch_parameters={"dataframe": df}
    )
        
    for validation_results in checkpoint_validation_results.run_results.values():
        print("\n" + "="*120)
        print("VALIDATION RESULTS")
        print("="*120)
        if checkpoint_validation_results.success:
            print("✅ All expectations passed!")
        else:
            print("❌ Some expectations failed!")
        print(f"Statistics: {validation_results.statistics}")

        print("\n📋 Detailed Expectation Results:\n")
        for idx, result in enumerate(validation_results.results, 1):
            expectation_type = result.expectation_config.type
            kwargs = result.expectation_config.kwargs
            success = result.success
            
            print(f"🔹 Expectation {idx}: {expectation_type}")
            print(f"\t➤ Kwargs: {kwargs}")
            print(f"\t✅ Success: {success}")
            
            if not success:
                if hasattr(result, 'result') and result.result:
                    unexpected = result.result.get("unexpected_list", None)
                    if unexpected:
                        print(f"\t⚠️ Unexpected values: {unexpected}")
                    elif "unexpected_percent" in result.result:
                        print(f"\t⚠️ Unexpected %: {result.result['unexpected_percent']:.2f}%")
                    elif "element_count" in result.result:
                        print(f"\t⚠️ Details: {result.result}")
            print("-" * 120)

        print("\n" + "="*120)
        print("VALIDATION COMPLETE")
        print("="*120)

    if not checkpoint_validation_results.success:
        raise AirflowException(f"Great Expectations validation failed for checkpoint '{checkpoint_name}'.\n")

def load_data():
    
    def setup_start_schema():
        print("--- Initializing Start Schema Creation ---")

        demographics_dim_query = """
            CREATE TABLE IF NOT EXISTS Dim_Demographics (
                demographic_id INT NOT NULL,
                age INT,
                age_category VARCHAR(50),
                gender VARCHAR(50),
                ethnicity VARCHAR(50),
                education_level VARCHAR(50),
                income_level VARCHAR(50),
                employment_status VARCHAR(50)
            ) ENGINE=ColumnStore;
        """
        lifestyle_dim_query = """
            CREATE TABLE IF NOT EXISTS Dim_Lifestyle (
                lifestyle_id INT NOT NULL,
                smoking_status VARCHAR(50),
                alcohol_consumption_per_week INT,
                physical_activity_minutes_per_week INT,
                diet_score FLOAT,
                sleep_hours_per_day FLOAT,
                screen_time_hours_per_day FLOAT
            ) ENGINE=ColumnStore;
        """
        medical_history_dim_query = """
            CREATE TABLE IF NOT EXISTS Dim_Medical_History (
                history_id INT NOT NULL,
                family_history_diabetes TINYINT,
                hypertension_history TINYINT,
                cardiovascular_history TINYINT
            ) ENGINE=ColumnStore;
        """
        clinical_measures_fact_query = """
            CREATE TABLE IF NOT EXISTS Fact_Clinical_Measures (
                fact_id INT NOT NULL,
                
                -- Foreign Keys (Logical Links)
                demographic_id INT,
                lifestyle_id INT,
                history_id INT,
                
                -- Physical Measurements
                heart_rate INT,
                bmi FLOAT,
                bmi_category VARCHAR(50),
                waist_to_hip_ratio FLOAT,
                systolic_bp INT,
                diastolic_bp INT,
                bp_category VARCHAR(50),
                
                -- Lab Results
                cholesterol_total FLOAT,
                hdl_cholesterol FLOAT,
                ldl_cholesterol FLOAT,
                triglycerides FLOAT,
                glucose_fasting FLOAT,
                glucose_postprandial FLOAT,
                insulin_level FLOAT,
                hba1c FLOAT,
                
                -- Analysis & Outcomes
                flag_undiagnosed_diabetes TINYINT,
                has_metabolic_syndrome TINYINT,
                diabetes_risk_score FLOAT,
                diagnosed_diabetes TINYINT,
                diabetes_stage VARCHAR(50)
            ) ENGINE=ColumnStore;
        """

        engine = get_mariadb_engine()
        try:
            with engine.begin() as conn:
                queries = [
                    demographics_dim_query, 
                    lifestyle_dim_query, 
                    medical_history_dim_query, 
                    clinical_measures_fact_query
                ]
                
                for query in queries:
                    print(f'Executing query into MariaDB ColumnStore:\n{query}')
                    conn.execute(text(query))
            
            print("Star schema tables checked/created.")

        except exc.SQLAlchemyError as e:
            print(f"Error creating schema: {e}")
            raise
    
    def create_data_marts():
        print("--- Initializing Data Mart Creation ---")
        
        # ---------------------------------------------------------
        # 1. DATA SCIENTIST MART (Wide Table - All Features, No IDs)
        # ---------------------------------------------------------
        sql_mart_ds = """
        CREATE OR REPLACE VIEW Mart_DataScience_Unified AS
        SELECT 
            -- Demographics
            d.age, d.age_category, d.gender, d.ethnicity, d.education_level, 
            d.income_level, d.employment_status,
            
            -- Lifestyle
            l.smoking_status, l.alcohol_consumption_per_week, 
            l.physical_activity_minutes_per_week, l.diet_score, 
            l.sleep_hours_per_day, l.screen_time_hours_per_day,
            
            -- Medical History
            h.family_history_diabetes, h.hypertension_history, h.cardiovascular_history,
            
            -- Clinical Measures (Facts)
            f.heart_rate, f.bmi, f.bmi_category, f.waist_to_hip_ratio, 
            f.systolic_bp, f.diastolic_bp, f.bp_category,
            f.cholesterol_total, f.hdl_cholesterol, f.ldl_cholesterol, f.triglycerides, 
            f.glucose_fasting, f.glucose_postprandial, f.insulin_level, f.hba1c,
            
            -- Targets / Outcomes
            f.flag_undiagnosed_diabetes, f.has_metabolic_syndrome, 
            f.diabetes_risk_score, f.diagnosed_diabetes, f.diabetes_stage

        FROM Fact_Clinical_Measures f
        JOIN Dim_Demographics d ON f.demographic_id = d.demographic_id
        JOIN Dim_Lifestyle l ON f.lifestyle_id = l.lifestyle_id
        JOIN Dim_Medical_History h ON f.history_id = h.history_id;
        """

        # ---------------------------------------------------------
        # 2. EXECUTIVE / ANALYST MART (Aggregated KPIs)
        # ---------------------------------------------------------
        # Note: ColumnStore handles aggregations very fast. 
        # This view provides instant insights without Analysts writing 'GROUP BY'
        sql_mart_exec = """
        CREATE OR REPLACE VIEW Mart_Executive_Summary AS
        SELECT 
            d.age_category,
            d.gender,
            d.income_level,
            
            COUNT(*) as total_population,
            
            -- Key Health KPIs
            AVG(f.bmi) as avg_bmi,
            AVG(f.diabetes_risk_score) as avg_risk_score,
            
            -- Prevalence Calculations (assuming 1=Yes, 0=No)
            SUM(f.diagnosed_diabetes) as count_diagnosed_diabetes,
            (SUM(f.diagnosed_diabetes) / COUNT(*)) * 100 as prevalence_rate_pct,
            
            SUM(f.flag_undiagnosed_diabetes) as count_potential_undiagnosed,
            SUM(f.has_metabolic_syndrome) as count_metabolic_syndrome

        FROM Fact_Clinical_Measures f
        JOIN Dim_Demographics d ON f.demographic_id = d.demographic_id
        GROUP BY d.age_category, d.gender, d.income_level;
        """

        # ---------------------------------------------------------
        # 3. CLINICAL OPS MART (Targeted Intervention List)
        # ---------------------------------------------------------
        # Focuses on modifiable risks (Lifestyle) + Biometrics
        sql_mart_ops = """
        CREATE OR REPLACE VIEW Mart_Clinical_Risk_Ops AS
        SELECT 
            -- Identification (Using IDs here purely for patient tracking if needed, usually we'd have a PatientHash)
            f.fact_id as case_id,
            
            -- Risk Factors
            f.diabetes_risk_score,
            f.diabetes_stage,
            f.hba1c,
            f.bmi_category,
            
            -- Actionable Lifestyle Levers
            l.smoking_status,
            l.physical_activity_minutes_per_week,
            l.diet_score,
            
            -- Alerts
            CASE WHEN f.systolic_bp > 140 THEN 1 ELSE 0 END as alert_hypertension,
            CASE WHEN f.hba1c > 6.5 THEN 1 ELSE 0 END as alert_uncontrolled_diabetes,
            
            -- Contact Context
            d.age,
            d.employment_status

        FROM Fact_Clinical_Measures f
        JOIN Dim_Demographics d ON f.demographic_id = d.demographic_id
        JOIN Dim_Lifestyle l ON f.lifestyle_id = l.lifestyle_id
        
        -- Filter: Only show people who actually need attention
        WHERE f.diabetes_risk_score > 0.5 
           OR f.diagnosed_diabetes = 1 
           OR f.flag_undiagnosed_diabetes = 1;
        """

        # Execution List
        views_to_create = [
            ("Data Scientist Unified", sql_mart_ds),
            ("Executive Summary", sql_mart_exec),
            ("Clinical Ops Risks", sql_mart_ops)
        ]

        engine = get_mariadb_engine()
        with engine.connect() as conn:
            trans = conn.begin()
            try:
                for name, sql in views_to_create:
                    print(f"Creating Mart: {name}...")
                    conn.execute(text(sql))
                
                trans.commit()
                print("\n--- Success! All Data Marts (Views) created. ---")
                print("Users can now query: SELECT * FROM Mart_DataScience_Unified LIMIT 5;")
                
            except Exception as e:
                print(f"Error creating marts: {e}")
                trans.rollback()

    setup_start_schema()
    create_data_marts()

    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(redis_transformed_data_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        df = retrieved_table.to_pandas()
    finally:
        redis_conn.close()

    demo_cols = ['age', 'age_category', 'gender', 'ethnicity', 'education_level', 'income_level', 'employment_status']
    life_cols = ['smoking_status', 'alcohol_consumption_per_week', 'physical_activity_minutes_per_week', 'diet_score', 'sleep_hours_per_day', 'screen_time_hours_per_day']
    hist_cols = ['family_history_diabetes', 'hypertension_history', 'cardiovascular_history']

    engine = get_mariadb_engine()

    with engine.connect() as conn:
        trans = conn.begin()
        
        try:
            # ==========================================================
            # 1. HANDLE DEMOGRAPHICS
            # ==========================================================
            print(f"\n[Demographics] Processing...")
            
            existing_map = {}
            result = conn.execute(text("SELECT * FROM Dim_Demographics"))
            for row in result.mappings():
                key = tuple(row[col] for col in demo_cols) 
                existing_map[key] = row['demographic_id']
            
            print(f"[Demographics] Existing records: {len(existing_map)}")

            max_id_res = conn.execute(text("SELECT MAX(demographic_id) FROM Dim_Demographics")).scalar()
            next_id = (max_id_res if max_id_res is not None else 0) + 1

            incoming_data_dicts = df[demo_cols].to_dict('records')
            new_rows = []
            seen_in_batch = set()

            for row_dict in incoming_data_dicts:
                key = tuple(row_dict[c] for c in demo_cols)
                if key not in existing_map and key not in seen_in_batch:
                    row_dict['demographic_id'] = next_id 
                    new_rows.append(row_dict)
                    existing_map[key] = next_id
                    seen_in_batch.add(key)
                    next_id += 1

            # Bulk Insert
            if new_rows:
                print(f"[Demographics] Inserting {len(new_rows)} new profiles...")
                insert_cols = ['demographic_id'] + demo_cols
                cols_str = ', '.join(insert_cols)
                params_str = ', '.join([f':{c}' for c in insert_cols])
                
                conn.execute(
                    text(f"INSERT INTO Dim_Demographics ({cols_str}) VALUES ({params_str})"),
                    new_rows
                )
            else:
                print("[Demographics] No new profiles found.")

            df['demographic_id'] = df[demo_cols].apply(tuple, axis=1).map(existing_map)


            # ==========================================================
            # 2. HANDLE LIFESTYLE 
            # ==========================================================
            print(f"\n[Lifestyle] Processing...")
            
            existing_map = {}
            result = conn.execute(text("SELECT * FROM Dim_Lifestyle"))
            for row in result.mappings():
                key = tuple(row[col] for col in life_cols)
                existing_map[key] = row['lifestyle_id']
                
            print(f"[Lifestyle] Existing records: {len(existing_map)}")

            max_id_res = conn.execute(text("SELECT MAX(lifestyle_id) FROM Dim_Lifestyle")).scalar()
            next_id = (max_id_res if max_id_res is not None else 0) + 1

            incoming_data_dicts = df[life_cols].to_dict('records')
            new_rows = []
            seen_in_batch = set()

            for row_dict in incoming_data_dicts:
                key = tuple(row_dict[c] for c in life_cols)
                if key not in existing_map and key not in seen_in_batch:
                    row_dict['lifestyle_id'] = next_id
                    new_rows.append(row_dict)
                    existing_map[key] = next_id
                    seen_in_batch.add(key)
                    next_id += 1

            if new_rows:
                print(f"[Lifestyle] Inserting {len(new_rows)} new records...")
                insert_cols = ['lifestyle_id'] + life_cols
                cols_str = ', '.join(insert_cols)
                params_str = ', '.join([f':{c}' for c in insert_cols])
                
                conn.execute(
                    text(f"INSERT INTO Dim_Lifestyle ({cols_str}) VALUES ({params_str})"),
                    new_rows
                )
            else:
                print("[Lifestyle] No new records found.")

            df['lifestyle_id'] = df[life_cols].apply(tuple, axis=1).map(existing_map)


            # ==========================================================
            # 3. HANDLE MEDICAL HISTORY 
            # ==========================================================
            print(f"\n[Medical History] Processing...")
            
            existing_map = {}
            result = conn.execute(text("SELECT * FROM Dim_Medical_History"))
            for row in result.mappings():
                key = tuple(row[col] for col in hist_cols)
                existing_map[key] = row['history_id']

            print(f"[Medical History] Existing records: {len(existing_map)}")

            max_id_res = conn.execute(text("SELECT MAX(history_id) FROM Dim_Medical_History")).scalar()
            next_id = (max_id_res if max_id_res is not None else 0) + 1

            incoming_data_dicts = df[hist_cols].to_dict('records')
            new_rows = []
            seen_in_batch = set()

            for row_dict in incoming_data_dicts:
                key = tuple(row_dict[c] for c in hist_cols)
                if key not in existing_map and key not in seen_in_batch:
                    row_dict['history_id'] = next_id
                    new_rows.append(row_dict)
                    existing_map[key] = next_id
                    seen_in_batch.add(key)
                    next_id += 1

            if new_rows:
                print(f"[Medical History] Inserting {len(new_rows)} new records...")
                insert_cols = ['history_id'] + hist_cols
                cols_str = ', '.join(insert_cols)
                params_str = ', '.join([f':{c}' for c in insert_cols])
                
                conn.execute(
                    text(f"INSERT INTO Dim_Medical_History ({cols_str}) VALUES ({params_str})"),
                    new_rows
                )
            else:
                print("[Medical History] No new records found.")

            df['history_id'] = df[hist_cols].apply(tuple, axis=1).map(existing_map)


            # ==========================================================
            # 4. LOAD FACT TABLE
            # ==========================================================
            print(f"\n[Fact Table] Processing Clinical Measures...")
            
            if not df.empty:
                num_rows = len(df)
                
                max_id_res = conn.execute(text("SELECT MAX(fact_id) FROM Fact_Clinical_Measures")).scalar()
                current_max_id = max_id_res if max_id_res is not None else 0
                next_fact_id = current_max_id + 1
                
                print(f"[Fact Table] Current Max ID: {current_max_id}. Preparing {num_rows} rows...")

                # Assign IDs to DataFrame directly (Vectorized is faster/cleaner)
                # Create a range of IDs: [next, next+1, ..., next+n-1]
                new_ids = np.arange(next_fact_id, next_fact_id + num_rows)
                df['fact_id'] = new_ids

                fact_cols_no_id = [
                    'demographic_id', 'lifestyle_id', 'history_id', 
                    'bmi', 'bmi_category', 'waist_to_hip_ratio', 
                    'systolic_bp', 'diastolic_bp', 'bp_category',
                    'heart_rate', 'cholesterol_total', 'hdl_cholesterol', 'ldl_cholesterol', 'triglycerides', 
                    'glucose_fasting', 'glucose_postprandial', 'insulin_level', 'hba1c',
                    'flag_undiagnosed_diabetes', 'has_metabolic_syndrome', 
                    'diabetes_risk_score', 'diagnosed_diabetes', 'diabetes_stage'
                ]
                
                all_cols = ['fact_id'] + fact_cols_no_id
                data_values = df[all_cols].where(pd.notnull(df), None).to_dict('records')

                cols_str = ', '.join(all_cols)
                params_str = ', '.join([f':{c}' for c in all_cols])
                
                sql = text(f"INSERT INTO Fact_Clinical_Measures ({cols_str}) VALUES ({params_str})")
                
                conn.execute(sql, data_values)
                print(f"[Fact Table] Successfully inserted {num_rows} rows. New Max ID: {new_ids[-1]}")

            else:
                print("[Fact Table] DataFrame is empty. Skipping insert.")

            # Commit Transaction
            trans.commit()
            print("\nSuccess! Data Load Complete.")

        except Exception as e:
            print(f"\n!!! ERROR: {e} !!!")
            print("Rolling back transaction...")
            trans.rollback()
            raise e

def feature_engineering():
    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(redis_transformed_data_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        df = retrieved_table.to_pandas()
    finally:
        redis_conn.close()

    '''Feature engineering'''
    df['mean_arterial_pressure'] = (df['systolic_bp'] + 2 * df['diastolic_bp']) / 3

    df['cholesterol_hdl_ratio'] = df['cholesterol_total'] / df['hdl_cholesterol']

    df['lifestyle_score'] = (
        (df['diet_score'] / 10) + 
        (df['physical_activity_minutes_per_week'] / 300) + 
        (df['sleep_hours_per_day'] / 8)
    ) / 3

    df['triglyceride_glucose_index'] = np.log(df['triglycerides'] * df['glucose_fasting'] / 2)

    created_features = ['mean_arterial_pressure', 'cholesterol_hdl_ratio', 'lifestyle_score', 'triglyceride_glucose_index']
    print(f'{created_features} columns created.')
    print(f"Feature engineering complete. DataFrame Shape: {df.shape}\n")

    redis_conn = get_redis_conn()
    try:
        table = pa.Table.from_pandas(df) 
        output_stream = pa.BufferOutputStream() 
        pq.write_table(table, output_stream) 
        serialized_data = output_stream.getvalue().to_pybytes() 
        redis_conn.set(redis_transformed_data_key_name, serialized_data) 
        print('Transformed data stored in redis...')
    finally:
        redis_conn.close()

def data_pre_processing():
    import mlflow
    import mlflow.sklearn
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder, OneHotEncoder

    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(redis_transformed_data_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        df = retrieved_table.to_pandas()
    finally:
        redis_conn.close()

    print(f"Initial DataFrame Shape: {df.shape}")
    print(f"Columns: {json.dumps(list(df.columns), indent=2)}")

    target_related_cols = [
        'diabetes_risk_score', 
        'diabetes_stage', 
        'diagnosed_diabetes', 
        'flag_undiagnosed_diabetes'
    ]

    '''Feature Selection'''
    redundant_cols_to_drop = ['systolic_bp', 'diastolic_bp', 'cholesterol_total']
    df.drop(columns=redundant_cols_to_drop, inplace=True)
    print(f"Feature selection complete. Removed {len(redundant_cols_to_drop)} redundant columns. DataFrame Shape: {df.shape}\n")

    '''Handle null values'''
    if df.isnull().values.any():
        feature_cols = [col for col in df.columns if col not in target_related_cols]
        for col in feature_cols:
            if df[col].dtype in ['float64', 'int64']:
                df[col] = df[col].fillna(df[col].median())
            else:
                if not df[col].mode().empty:
                    df[col] = df[col].fillna(df[col].mode()[0])
        print("Null values handled.")
    else:
        print('No null values.')

    '''Data Cleaning'''
    df = df.dropna()

    df = df.drop_duplicates()

    num_cols = df.select_dtypes(include=[np.number]).columns

    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        # Capping values
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])

    print(f"Data cleaning complete. DataFrame Shape: {df.shape}\n")

    '''Data Splitting'''
    y = df['diabetes_stage']
    X = df.drop(columns=target_related_cols)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    X_train.reset_index(drop=True, inplace=True)
    X_test.reset_index(drop=True, inplace=True)
    y_train.reset_index(drop=True, inplace=True)
    y_test.reset_index(drop=True, inplace=True)
    print(f"Split data into train-test.")

    '''Encoding'''
    target_le = LabelEncoder()

    ordinal_cols = [
        'education_level', 'income_level', 'smoking_status', 
        'bp_category', 'bmi_category', 'age_category'
    ]
    ordinal_categories = [
        ['No formal', 'Highschool', 'Graduate', 'Postgraduate'],          
        ['Low', 'Lower-Middle', 'Middle', 'Upper-Middle', 'High'],        
        ['Never', 'Former', 'Current'],                                   
        ['Normal', 'Elevated', 'Hypertension Stage 1', 'Hypertension Stage 2'], 
        ['Underweight', 'Normal', 'Overweight', 'Obese Class I', 'Obese Class II'], 
        ['Young Adult', 'Early Middle Age', 'Late Middle Age', 'Young Senior', 'Elderly'] 
    ]
    nominal_cols = [
        'gender', 'ethnicity', 'employment_status'
    ]
    numerical_cols = [col for col in X.columns if col not in ordinal_cols + nominal_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('ord', OrdinalEncoder(categories=ordinal_categories), ordinal_cols),
            ('nom', OneHotEncoder(drop='first', sparse_output=False), nominal_cols)
        ],
        remainder='passthrough',       # Critical: Keeps numerical columns instead of dropping them
        verbose_feature_names_out=False # Critical: Keeps column names clean (e.g., 'age' instead of 'remainder__age')
    )
    preprocessor.set_output(transform="pandas")

    # setting mlflow configs
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"     # 5 seconds max per request
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "1" # Only try once, don't wait
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "False"
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("diabetes_prediction_experiment")

    with mlflow.start_run() as run:
        print(f"[Mlflow] Starting Run ID: {run.info.run_id}")

        target_le.fit(y_train)
        mlflow.sklearn.log_model(
            sk_model=target_le,
            name="target_encoder",
            registered_model_name="Diabetes_Target_Encoder"
        )
        print("Target Encoder registered successfully.")

        preprocessor.fit(X_train)
        model_info = mlflow.sklearn.log_model(
            sk_model=preprocessor,
            name="preprocessing_pipeline",
            registered_model_name="Diabetes_Preprocessor"
        )
        print("Processor successfully fitted and registered to MLflow.")

        def build_feature_schema(X_train):
            schema = {}
            for col in X_train.columns:
                s = X_train[col]
                if s.dtype == 'object' or s.dtype.name == 'category':
                    schema[col] = {
                        "type": "categorical",
                        "required": True,
                        "allow_null": bool(s.isnull().any()),
                        "allowed_values": sorted(s.dropna().unique().tolist())
                    }
                else:
                    schema[col] = {
                        "type": "numeric",
                        "required": True,
                        "allow_null": bool(s.isnull().any()),
                        "min": float(s.min()),
                        "max": float(s.max()),
                        "integer_only": bool(np.allclose(s.dropna() % 1, 0))
                    }
            return schema
        schema = build_feature_schema(X_train)
        mlflow.log_dict(schema, "feature_schema.json")
        print("X_train schema successfully registered to MLflow.")
        
        print(f"Model URI: {model_info.model_uri}")

    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    y_train = target_le.transform(y_train)
    y_test = target_le.transform(y_test)

    redis_conn = get_redis_conn()
    try:
        table = pa.Table.from_pandas(X_train_processed) 
        output_stream = pa.BufferOutputStream() 
        pq.write_table(table, output_stream) 
        serialized_data = output_stream.getvalue().to_pybytes() 
        redis_conn.set(x_train_key_name, serialized_data) 
        print('X_train_processed stored in redis...')
        
        buffer = BytesIO()
        np.save(buffer, y_train)
        serialized_array = buffer.getvalue()
        redis_conn.set(y_train_key_name, serialized_array)
        print('y_train_processed stored in redis...')
        
        table = pa.Table.from_pandas(X_test_processed) 
        output_stream = pa.BufferOutputStream() 
        pq.write_table(table, output_stream) 
        serialized_data = output_stream.getvalue().to_pybytes() 
        redis_conn.set(x_test_key_name, serialized_data) 
        print('X_test_processed stored in redis...')
        
        buffer = BytesIO()
        np.save(buffer, y_test)
        serialized_array = buffer.getvalue()
        redis_conn.set(y_test_key_name, serialized_array)
        print('y_test_processed stored in redis...')
        
    finally:
        redis_conn.close()

def model_development():
    import mlflow
    import mlflow.sklearn
    from xgboost import XGBClassifier
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import RandomizedSearchCV
    from scipy.stats import uniform, randint

    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(x_train_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        X_train = retrieved_table.to_pandas()

        serialized_array = redis_conn.get(y_train_key_name)
        buffer = BytesIO(serialized_array)
        y_train = np.load(buffer, allow_pickle=False)
    finally:
        redis_conn.close()

    lr_params = {
        'C': uniform(0.1, 10),
        'solver': ['lbfgs', 'saga'], 
        'max_iter': [1000] 
    }

    rf_params = {
        'n_estimators': randint(50, 200),
        'max_depth': randint(3, 10),
        'min_samples_split': randint(2, 10)
    }

    xgb_params = {
        'n_estimators': randint(50, 200),
        'learning_rate': uniform(0.01, 0.3),
        'max_depth': randint(3, 10),
        'subsample': uniform(0.6, 0.4)
    }

    def tune_model(model, params, X, y, name, n_iter=1):
        print(f"⚡ Tuning {name}...")
        # cv=5 and n_iter=2 (low iterations for speed pipeline testing)
        search = RandomizedSearchCV(
            model, 
            param_distributions=params, 
            n_iter=n_iter, 
            cv=5, 
            scoring='accuracy', 
            n_jobs=1,
            random_state=42
        )
        search.fit(X, y)
        print(f"✅ {name} Best Score: {search.best_score_:.4f}")
        return search.best_estimator_, search.best_params_

    mlflow_current_run_id = None

    # setting mlflow configs
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"     # 5 seconds max per request
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "1" # Only try once, don't wait
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "False"
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("diabetes_prediction_experiment")

    with mlflow.start_run() as run:
        print(f"Starting Ensemble Run ID: {run.info.run_id}")
        mlflow_current_run_id = run.info.run_id
        
        # 1. Logistic Regression
        best_lr, lr_best_params = tune_model(LogisticRegression(), lr_params, X_train, y_train, "LogisticRegression")
        
        # 2. Random Forest
        best_rf, rf_best_params = tune_model(RandomForestClassifier(), rf_params, X_train, y_train, "RandomForest")
        
        # # 3. XGBoost (Use Encoded Y)
        # best_xgb, xgb_best_params = tune_model(XGBClassifier(eval_metric='logloss'), xgb_params, X_train, y_train, "XGBoost")

        # Prefix keys (e.g. 'lr_C') so they don't overwrite each other in MLflow
        mlflow.log_params({f"lr_{k}": v for k, v in lr_best_params.items()})
        mlflow.log_params({f"rf_{k}": v for k, v in rf_best_params.items()})
        # mlflow.log_params({f"xgb_{k}": v for k, v in xgb_best_params.items()})

        print("⚡ Training Final Voting Ensemble...")
        
        ensemble = VotingClassifier(
            estimators=[
                ('lr', best_lr),
                ('rf', best_rf),
                # ('xgb', best_xgb)
            ],
            voting='soft',
            # weights=[1, 2, 3]
            weights=[1, 2]
        )
        
        ensemble.fit(X_train, y_train)

        mlflow.sklearn.log_model(
            sk_model=ensemble,
            name="voting_ensemble",
            registered_model_name="Diabetes_Voting_Ensemble"
        )
        
        print("✅ Ensemble registered successfully.")

    redis_conn = get_redis_conn()
    try:
        redis_conn.set(mlflow_model_run_id_key_name, mlflow_current_run_id)
    finally:
        redis_conn.close()

def model_evaluation():
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import accuracy_score, f1_score
    from mlflow.tracking import MlflowClient

    def evaluate_and_promote_model(run_id, model_name, X_test, y_test, threshold=0.75):

        # setting mlflow configs
        os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = "5"     # 5 seconds max per request
        os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = "1" # Only try once, don't wait
        os.environ["GIT_PYTHON_REFRESH"] = "quiet"
        os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "False"
        mlflow.set_tracking_uri("http://mlflow:5000")
        
        client = MlflowClient()
        
        print(f"⚡ Evaluating Run ID: {run_id} for Model: {model_name}")

        model_uri = f"runs:/{run_id}/voting_ensemble"
        model = mlflow.sklearn.load_model(model_uri)
        
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"📊 Evaluation Results: Accuracy={acc:.4f}, F1={f1:.4f}")
        
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("test_accuracy", acc)
            mlflow.log_metric("test_f1_score", f1)
        
        if acc >= threshold:
            print(f"✅ Model passed threshold ({acc:.4f} >= {threshold}). Promoting...")
            
            # Optimize search: Query directly by run_id
            versions = client.search_model_versions(f"run_id='{run_id}'")
            
            if versions:
                current_version = versions[0].version
                
                # [FIX] Use set_registered_model_alias instead of transition_stage
                client.set_registered_model_alias(
                    name=model_name,
                    alias="staging", 
                    version=current_version
                )
                
                print(f"🚀 Model Version {current_version} is now aliased as '@staging'.")
            else:
                print("⚠️ Could not find registered model version for this run.")
                
        else:
            print(f"❌ Model failed threshold ({acc:.4f} < {threshold}). No alias assigned.")

    redis_conn = get_redis_conn()
    try:
        redis_retrieved_diatetes_data = redis_conn.get(x_test_key_name) 
        buffer_reader = pa.BufferReader(redis_retrieved_diatetes_data) 
        retrieved_table = pq.read_table(buffer_reader) 
        X_test = retrieved_table.to_pandas()
        
        serialized_array = redis_conn.get(y_test_key_name)
        buffer = BytesIO(serialized_array)
        y_test = np.load(buffer, allow_pickle=False)

        mlflow_run_id = redis_conn.get(mlflow_model_run_id_key_name).decode('utf-8')
    finally:
        redis_conn.close()

    evaluate_and_promote_model(
        run_id=mlflow_run_id,
        model_name="Diabetes_Voting_Ensemble",
        X_test=X_test,
        y_test=y_test,
        threshold=0.80
    )

default_args = {
    "owner": "Abhash Rai",
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id='diabetes_pipeline',
    default_args=default_args,
    description="Pipiline of data ingestion, data pre-processing, model development, and model evaluation",
    tags=['mlops', 'etl'],
    start_date=datetime(2025, 5, 24),
    schedule='0 8 * * 1',
    catchup=False,
) as dag:
    
    task_extract = PythonOperator(
        task_id='extraction',
        python_callable=extract_data,
    )

    task_post_extraction_gx = PythonOperator(
        task_id='great_expectation_post_extraction_validation',
        python_callable=great_expectation_post_extraction_validation,
    )

    task_transformation = PythonOperator(
        task_id='transformation',
        python_callable=transform_data,
    )

    task_post_transformation_gx = PythonOperator(
        task_id='great_expectation_post_transformation_validation',
        python_callable=great_expectation_post_transformation_validation,
    )
    
    task_load = PythonOperator(
        task_id='loading',
        python_callable=load_data,
    )
    
    task_feature_engineering = PythonOperator(
        task_id='feature_engineering',
        python_callable=feature_engineering,
    )
    
    task_data_pre_processing = PythonOperator(
        task_id='data_pre_processing',
        python_callable=data_pre_processing,
    )
    
    task_model_development = PythonOperator(
        task_id='model_development',
        python_callable=model_development,
    )
    
    task_model_evaluation = PythonOperator(
        task_id='model_evaluation',
        python_callable=model_evaluation,
    )

    task_extract >> task_post_extraction_gx >> task_transformation >> task_post_transformation_gx >> task_load >> task_feature_engineering >> task_data_pre_processing >> task_model_development >> task_model_evaluation
