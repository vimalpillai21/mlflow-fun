import logging
import warnings
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
import mlflow
import mlflow.sklearn

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, required=False, default=0.7)
parser.add_argument("--l1_ratio", type=float, required=False, default=0.7)

args = parser.parse_args()

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(42)
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    data = pd.read_csv("data/winequality-red.csv",sep=";", index_col=False)
    train, test = train_test_split(data)
    train_x = train.drop(["quality"],axis=1)
    train_y = train[["quality"]]
    test_x = test.drop(["quality"],axis=1)
    test_y = test[["quality"]]

    alpha = args.alpha
    l1_ratio = args.l1_ratio
    last_run = mlflow.last_active_run()
    if last_run:
        print(f"last active run id - {last_run.info.run_id}")
        print(f"last active run name - {last_run.info.run_name}")

    
    print(f"tracking uri - {mlflow.get_tracking_uri()}")
    if os.environ.get("MLFLOW_RUN_ID"):
        run_ctx = mlflow.start_run()
        exp = mlflow.get_experiment(mlflow.active_run().info.experiment_id)
    else:
        exp = mlflow.set_experiment(experiment_name="experiment_8")
        mlflow.start_run(experiment_id=exp.experiment_id)
    print(f"Name - {exp.name}")
    print(f"Exp ID - {exp.experiment_id}")
    print(f"Tags - {exp.tags}")
    print(f"Lifecycle Stage - {exp.lifecycle_stage}")
    print(f"Creation Time - {exp.creation_time}")
    print(f"Artifact Location - {exp.artifact_location}")
    with run_ctx:
        
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x,train_y)

        predicted_qualities = lr.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, predicted_qualities)

        print(f"Elasticnet model (alpha={alpha}, l1_ratio={l1_ratio})")
        print(f"RMSE: {rmse}")
        print(f"MAE: {mae}")
        print(f"R2: {r2}")
        params = {
            "alpha": alpha,
            "l1_ratio": l1_ratio
        }
        metrics = {
            "rmse": rmse,
            "mae": mae,
            "r2": r2
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(lr,"sk_model2")    
        run = mlflow.active_run()
        print(f"active run name {run.info.run_name}")
        print(f"active run id {run.info.run_id}")
        last_run = mlflow.last_active_run()
        print(f"last active run id {last_run.info.run_id}")
        print(f"last active run name {last_run.info.run_name}")
# mlflow ui --backend-store-uri ./mytracks
# mlflow run --entry-point ElasticNet -P alpha=0.5 -P l1_ratio=0.5 --experiment-name "project exp 1" .
# export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
# mlflow run --entry-point ElasticNet -P alpha=0.5 -P l1_ratio=0.5 --experiment-name="hello1" --env-manager=local .
# mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./ml-artifacts --host 127.0.0.1 --port 5000


