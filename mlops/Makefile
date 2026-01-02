# 1. Standard Start: Starts containers (uses cached images if available)
up:
	@echo "Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./dags ./logs ./plugins
	HOST_UID=$(shell id -u) docker compose up -d

# 2. Rebuild & Start: Forces a rebuild of images (use when you change Dockerfiles or requirements)
build:
	@echo "Rebuilding and Starting MLOps Platform with User ID: $(shell id -u)"
	@mkdir -p ./dags ./logs ./plugins
	HOST_UID=$(shell id -u) docker compose up -d --build

# 3. Stop: Stops and removes containers
down:
	docker compose down

# 4. Logs: Follows the logs of all services
logs:
	docker compose logs -f