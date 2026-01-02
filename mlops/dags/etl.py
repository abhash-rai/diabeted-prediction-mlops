import redis
from minio import Minio
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python_operator import PythonOperator

def extract_data():

    redis_address = "127.0.0.1"
    redis_port = 6379
    redis_password = "redis"

    minio_address = "localhost:9000"
    minio_user = "minio"
    minio_password = "minio123"
    minio_bucket = "diabetes-raw"
    minio_object = "diabetes_dataset.csv"

    client = Minio(minio_address, minio_user, minio_password, secure=False)
    try:
        response = client.get_object(minio_bucket, minio_object)
        df = pd.read_csv(response)
        print('Read data from minio:')
        print(df)
    finally:
        response.close()
        response.release_conn()

    redis_conn = redis.Redis(host=redis_address, port=redis_port, password=redis_password)
    try:
        table = pa.Table.from_pandas(df) 
        output_stream = pa.BufferOutputStream() 
        pq.write_table(table, output_stream) 
        serialized_data = output_stream.getvalue().to_pybytes() 
        redis_conn.set("raw_diabetes_data", serialized_data) 
    finally:
        redis_conn.close()

default_args = {
    "owner": "Abhash Rai",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "email": ["Abhash.Rai@mail.bcu.ac.uk"],
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id='etl_pipeline',
    default_args=default_args,
    description="Pipiline to ETL into mariadb",
    schedule_interval='@daily',
    tags=['mlops', 'etl'],
) as dag:
    
    task_extract = PythonOperator(
        task_id='extract',
        python_callable=extract_data,
    )
    task_extract