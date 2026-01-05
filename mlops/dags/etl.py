import json
import redis
import urllib.parse 
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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
    
    setup_start_schema()
    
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
        
default_args = {
    "owner": "Abhash Rai",
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id='etl_pipeline',
    default_args=default_args,
    description="Pipiline to ETL into mariadb",
    tags=['mlops', 'etl'],
    start_date=datetime(2025, 5, 24),
    schedule='@daily',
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

    task_extract >> task_post_extraction_gx >> task_transformation >> task_post_transformation_gx >> task_load
