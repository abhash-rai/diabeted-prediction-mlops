
# Diabetes Prediction & MLOps Platform

A comprehensive, end-to-end MLOps platform for diabetes risk prediction. This system orchestrates the entire lifecycle—from raw data ingestion to real-time inference—integrating MariaDB ColumnStore for analytics and automated drift monitoring.

This work is based on: [https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset](https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset)

## System Architecture

<img width="2735" height="1864" alt="full-pipeline" src="https://github.com/user-attachments/assets/b302a685-9107-4842-b0f2-dc5c04ba0b1f" />

*   **MinIO:** S3-compatible object storage for raw datasets and MLflow artifacts.
*   **Airflow (Celery Executor):** Scalable workflow orchestration for ETL, training, and monitoring pipelines.
*   **MariaDB ColumnStore:** Columnar database optimized for high-performance Data Marts.
*   **MLflow:** Centralized model registry and experiment tracking.
*   **FastAPI:** Real-time inference API and monitoring dashboard.
*   **Jupyter Lab:** Interactive environment for EDA and SQL-based reporting.
*   **PostgreSQL:** Backend metastore for Airflow and MLflow.

---

## Prerequisites

Ensure the following are installed on your system:
1.  **Docker** & **Docker Compose**
2.  **Make** (Standard build automation tool)

### Docker Permission Setup (Linux)
To run Docker commands without `sudo` (required for the Makefile), execute the following and **re-login**:

```bash
sudo usermod -aG docker $USER
newgrp docker
```

---

## Installation & Management

The project uses a `Makefile` to handle file synchronization, container orchestration, and database provisioning.

### 1. Setup
Clone the repository and navigate to the project root:

```bash
git clone <repository_url>
cd <repository_folder>/mlops
```

### 2. First-Time Initialization
Run the following command to initialize the project. This will create necessary directories, copy scripts/notebooks to their respective containers, build the images, and provision the ColumnStore database.

```bash
make newstart
```
*Use this command for the initial setup or after running a full clean.*

### 3. operational Commands

| Command | Description |
| :--- | :--- |
| **`make up`** | Starts the containers without rebuilding. Use this to resume work after a shutdown. |
| **`make down`** | Stops containers and removes volumes. |
| **`make build`** | Rebuilds the Docker images and restarts the services. |
| **`make clean`** | **WARNING:** Stops containers and performs a deep clean. This deletes all data volumes and locally mapped configuration folders using `sudo`. |

---

## Service Endpoints

| Service | URL | Description |
| :--- | :--- | :--- |
| **Prediction API** | [http://localhost:8000](http://localhost:8000) | Inference & Monitoring Frontend |
| **Airflow UI** | [http://localhost:8080](http://localhost:8080) | Pipeline Orchestration |
| **MLflow UI** | [http://localhost:5000](http://localhost:5000) | Model Experiments & Registry |
| **MinIO Console** | [http://localhost:9001](http://localhost:9001) | Object Storage Browser |
| **Jupyter Lab** | [http://localhost:8888](http://localhost:8888) | Analytics Workbench |

---

## Usage Guide

### 1. Pipeline Execution (Airflow)
1.  Access the [Airflow UI](http://localhost:8080).
2.  Locate the **`diabetes_pipeline`** DAG.
      <img width="805" height="92" alt="airflow_diabetes_pipeline" src="https://github.com/user-attachments/assets/8487bd6b-85cd-40f0-a126-19075e86a8e2" />
      
3.  Press the **trigger** switch to trigger the workflow.
4.  Wait for completion. This pipeline processes raw data, populates MariaDB ColumnStore, and registers the model in MLflow.
    *   *Note: Schedule intervals and ownership can be modified directly in the DAG file.*

### 2. Inference & Monitoring (FastAPI)
1.  **Predict:** Go to [http://localhost:8000](http://localhost:8000), enter patient vitals, and click **Predict Risk**.
      <img width="761" height="567" alt="webapp_inference_page" src="https://github.com/user-attachments/assets/cbebd6e6-364c-4ae4-8428-a0e8ca24f300" />

2.  **Monitor:** After accumulating predictions, return to Airflow and trigger the **`evidently_pipeline`**. Once complete, view the Data Drift Report at [http://localhost:8000/monitoring](http://localhost:8000/monitoring).

### 3. Advanced Analytics (Jupyter Lab)
Navigate to [Jupyter Lab](http://localhost:8888). The `make newstart` command has automatically populated the workspace with these notebooks:

*   **`Exploratory_Data_Analysis.ipynb`**: Statistical visualization of raw data.
*   **`Standardized_Reporting_Data_Marts.ipynb`**: Connects to **MariaDB ColumnStore** for high-performance querying of processed data.
*   **`Ad_Hoc_Analysis_Raw_Querying.ipynb`**: Custom SQL analysis.
