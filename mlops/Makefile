# 1. Standard Start: Starts containers (uses cached images if available)
up:
	@echo "Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./jupyter-notebooks ./dags ./logs ./plugins
	HOST_UID=$(shell id -u) docker compose up -d

# 2. Rebuild & Start: Forces a rebuild of images (use when you change Dockerfiles or requirements)
build:
	@echo "Rebuilding and Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./jupyter-notebooks ./dags ./logs ./plugins
	HOST_UID=$(shell id -u) docker compose up -d --build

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
	@echo "Removing data volumes..."
	sudo rm -rf jupyter-notebooks logs mariadb-columnstore mariadb-data minio-data plugins postgres-db-volume redis-data
	@echo "All volumes cleaned!"