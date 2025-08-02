# inference.py

import os
import pandas as pd
import xgboost as xgb
import joblib
import json
from io import StringIO

def model_fn(model_dir):
    model_path = os.path.join(model_dir, "xgboost-model.joblib")
    model = joblib.load(model_path)
    return model

def input_fn(input_data, content_type):
    if content_type == "text/csv":
        return pd.read_csv(StringIO(input_data), header=None)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

def predict_fn(input_data, model):
    # Predict class probabilities
    return model.predict_proba(input_data)[:, 1]

def output_fn(prediction, accept):
    if accept == "application/json":
        return json.dumps(prediction.tolist()), accept
    elif accept == "text/csv":
        return ",".join(str(p) for p in prediction.tolist()), accept
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
