# Industrial Predictive Maintenance & Failure Diagnosis

An end-to-end machine learning project that predicts potential industrial machine failures using sensor data.

**Live Render Deployment**
https://industrial-predictive-maintenance-3ivf.onrender.com

## Project Overview

This project uses machine learning to identify potential machine failures based on:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine product type

The model uses XGBoost and provides predictions through a FastAPI application.

## Technologies

- Python 3.10
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- FastAPI
- Pytest
- Docker
- Git and GitHub

## Model

The project uses the AI4I 2020 Predictive Maintenance Dataset.

The trained preprocessing and prediction pipeline is saved using Joblib.

## API

The FastAPI application provides:

- GET / - API welcome endpoint
- POST /predict - Machine failure prediction

Interactive API documentation is available at `/docs`.

## Docker

Build the image:

```bash
docker build -t predictive-maintenance-api:cpu .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name predictive-maintenance-container predictive-maintenance-api:cpu
```

## Dataset Limitation

The AI4I 2020 dataset is synthetic and simulated. Model performance on this dataset does not establish performance in real industrial environments.

## Project Status

- Exploratory Data Analysis
- Data preprocessing
- Model training and evaluation
- Hyperparameter tuning
- SHAP explainability
- Reusable ML pipeline
- FastAPI integration
- Automated API testing
- Docker deployment
- CI/CD and monitoring: In progress
