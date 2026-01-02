from minio import Minio
import pandas as pd

client = Minio("localhost:9000", "minio", "minio123", secure=False)

bucket = "diabetes-raw"
obj = "diabetes_dataset.csv"

response = client.get_object(bucket, obj)

try:
    df = pd.read_csv(response)
    print(df)
finally:
    response.close()
    response.release_conn()
