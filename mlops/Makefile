newstart:
	@echo "Rebuilding and Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./mlruns ./api ./jupyter-notebooks ./dags ./logs ./plugins
	cp -r ./scripts/fastapi/. ./api/
	cp ./scripts/diabetes_pipeline.py ./dags/
	cp ./scripts/model_monitoring_pipeline.py ./dags/
	cp ./scripts/Ad_Hoc_Analysis_Raw_Querying.ipynb ./jupyter-notebooks/
	cp ./scripts/Exploratory_Data_Analysis.ipynb ./jupyter-notebooks/
	cp ./scripts/Standardized_Reporting_Data_Marts.ipynb ./jupyter-notebooks/
	#cp ./scripts/test_etl.ipynb ./jupyter-notebooks/
	#cp ./scripts/test_modeling.ipynb ./jupyter-notebooks/
	#cp ./scripts/test_mlflow.ipynb ./jupyter-notebooks/
	#cp ./scripts/test_postgres.ipynb ./jupyter-notebooks/
	#cp ./scripts/test_evidently_ai.ipynb ./jupyter-notebooks/
	HOST_UID=$(shell id -u) docker compose up -d --build
	@echo "Waiting for mcs1 to initialize..."
	sleep 10
	docker exec mcs1 provision mcs1
	@echo "Waiting for Airflow to initialize..."
	sleep 15
	@echo "Unpausing and triggering DAGs..."
	docker compose exec airflow-scheduler airflow dags unpause diabetes_pipeline
# 	docker compose exec airflow-scheduler airflow dags unpause model_monitoring_pipeline
# 	docker compose exec airflow-scheduler airflow dags trigger diabetes_pipeline
# 	docker compose exec airflow-scheduler airflow dags trigger model_monitoring_pipeline
	@echo "MLOps Platform is ready!"

up:
	@echo "Starting MLOps Platform with User ID: $(shell id -u)"
	HOST_UID=$(shell id -u) docker compose up -d

build:
	@echo "Building MLOps Platform with User ID: $(shell id -u)"
	HOST_UID=$(shell id -u) docker compose up -d --build

down:
	docker compose down -v --remove-orphans

clean:
	@echo "WARNING: This will remove ALL data volumes and containers!"
	@echo "Press Ctrl+C within 5 seconds to cancel..."
	@sleep 5
	@echo "Stopping containers..."
	docker compose down -v --remove-orphans
	@echo "Pruning unused volumes..."
	docker volume prune -f
	@echo "Removing host directories..."
	sudo rm -rf mlruns api jupyter-notebooks logs dags mariadb-columnstore mariadb-data minio-data plugins postgres-db-volume redis-data
	@echo "All volumes and temporary data cleaned!"