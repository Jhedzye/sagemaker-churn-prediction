# Churn Prediction Using Amazon SageMaker

This project builds an end-to-end customer churn prediction pipeline using AWS SageMaker.

## Problem
Churn prediction helps businesses identify customers likely to leave. Early intervention = higher retention = higher revenue.

##  Tools Used
- Python
- SageMaker
- XGBoost
- Pandas
- boto3
- SageMaker Studio

##  What’s Included
- Data preparation
- Model training (XGBoost via `train.py`)
- Model packaging (`model.tar.gz`)
- Deployment via SageMaker endpoint
- Real-time inference (`predictor.predict`)

##  Sample Prediction
The model outputs binary churn predictions: `1` (will churn), `0` (won't churn).

##  Files
- `Churn_Final_Submission.ipynb`: Full walkthrough.
- `train.py`: Training script.
- `inference.py`: Script for handling deployment inference.
- `model.tar.gz`: Model and handler packaged.
- `data/`: Train/test CSVs used.

##  Screenshots
See `/screenshots` for logs and output.


## Status: Deployed Successfully

