import redis
import pickle

import pandas as pd

import pyarrow as pa
import pyarrow.parquet as pq

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

from datetime import datetime, timedelta
from textwrap import dedent

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python_operator import PythonOperator

def data_ingestion():
    iris_df = pd.read_csv("iris.csv", names=["F1", "F2", "F3", "F4", "T1"])

    iris_df['T1'] = iris_df['T1'].str.replace('Iris-', '')

    print(f"Unique target classes are: {iris_df['T1'].unique()}")

    redis_conn = redis.Redis(host="127.0.0.1", port=6379) # , db=redis_db 
    table = pa.Table.from_pandas(iris_df) 
    output_stream = pa.BufferOutputStream() 
    pq.write_table(table, output_stream) 
    serialized_data = output_stream.getvalue().to_pybytes() 
    redis_conn.set("lab7_processed_data", serialized_data) 

    redis_conn.close()

def model_development():
    redis_conn = redis.Redis(host="127.0.0.1", port=6379) # , db=redis_db 
    
    retrieved_data = redis_conn.get("lab7_processed_data") 
    buffer_reader = pa.BufferReader(retrieved_data) 
    retrieved_table = pq.read_table(buffer_reader) 
    deserialized_df = retrieved_table.to_pandas()
    print(f"Unique target classes are: {deserialized_df['T1'].unique()}") 

    X = deserialized_df.iloc[:, :-1].values
    y = deserialized_df.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    
    X_train = scaler.fit_transform(X_train)

    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(X_train, y_train)
    
    X_test = scaler.transform(X_test)
    y_pred = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    print(f'Accuracy: {accuracy * 100:.2f}%')
    print(conf_matrix)

    model_pickle = pickle.dumps(classifier)  # model_pickle is a bytes object
    redis_conn.set("lab7_model_pickle", model_pickle) 

    redis_conn.close()

# END PythonFunc

default_args = {
    "owner": "<your name>",
    "depends_on_past": False,
    "email": ["studentemail@mail.bcu.ac.uk"],
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    "lab7",
    default_args=default_args,
    description="A simple example DAG",
    schedule_interval=timedelta(days=1),
    start_date=datetime(2021, 10, 10),
    catchup=False,
    tags=["example"],
) as dag:
    data_ingestion_task = PythonOperator(
        task_id="data_ingestion",
        python_callable=data_ingestion
    )
    model_development_task = PythonOperator(
        task_id="model_development",
        python_callable=model_development
    )
    data_ingestion_task >> model_development_task

