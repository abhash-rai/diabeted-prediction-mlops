# 1. Standard Start: Starts containers (uses cached images if available)
up:
	@echo "Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./jupyter-notebooks ./dags ./logs ./plugins
	HOST_UID=$(shell id -u) docker compose up -d

# 2. Rebuild & Start: Forces a rebuild of images (use when you change Dockerfiles or requirements)
build:
	@echo "Rebuilding and Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./jupyter-notebooks ./dags ./logs ./plugins
	cp ./scripts/diabetes_pipeline.py ./dags/
	cp ./scripts/Ad_Hoc_Analysis_Raw_Querying.ipynb ./jupyter-notebooks/
	cp ./scripts/Exploratory_Data_Analysis.ipynb ./jupyter-notebooks/
	cp ./scripts/Standardized_Reporting_Data_Marts.ipynb ./jupyter-notebooks/
	cp ./scripts/test_etl.ipynb ./jupyter-notebooks/
	cp ./scripts/test_modeling.ipynb ./jupyter-notebooks/
	HOST_UID=$(shell id -u) docker compose up -d --build
	@echo "Waiting for mcs1 to initialize..."
	sleep 10
	docker exec mcs1 provision mcs1

# 3. Stop: Stops and removes containers
down:
	docker compose down -v --remove-orphans

# 4. Logs: Follows the logs of all services
logs:
	docker compose logs -f

clean:
	@echo "WARNING: This will remove ALL data volumes and containers!"
	@echo "Press Ctrl+C within 5 seconds to cancel..."
	@sleep 5
	@echo "Stopping containers..."
	docker compose down -v --remove-orphans
	@echo "Pruning unused volumes..."
	docker volume prune -f
	@echo "Removing host directories..."
	sudo rm -rf jupyter-notebooks logs mariadb-columnstore mariadb-data minio-data plugins postgres-db-volume redis-data
	@echo "All volumes and temporary data cleaned!"