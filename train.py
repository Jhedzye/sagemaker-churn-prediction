import argparse
import os
import pandas as pd
import xgboost as xgb
import joblib

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Required SageMaker args
    parser.add_argument("--output-data-dir", type=str, default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))

    # Hyperparameters passed by SageMaker
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--eta", type=float, default=0.2)
    parser.add_argument("--num_round", type=int, default=100)
    parser.add_argument("--objective", type=str, default="binary:logistic")

    args = parser.parse_args()

    # Load training data
    data = pd.read_csv(os.path.join(args.train, "train.csv"), header=None)
    y = data.iloc[:, 0]
    X = data.iloc[:, 1:]

    # Train XGBoost model using passed hyperparameters
    model = xgb.XGBClassifier(
        max_depth=args.max_depth,
        eta=args.eta,
        objective=args.objective,
        num_boost_round=args.num_round,
        use_label_encoder=False,
        eval_metric="logloss"
    )

    model.fit(X, y)

    # Save model
    joblib.dump(model, os.path.join(args.model_dir, "xgboost-model.joblib"))

