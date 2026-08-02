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
parser.add_argument("--alpha", type=float, required=False, default=0.4)
parser.add_argument("--l1_ratio", type=float, required=False, default=0.4)

args = parser.parse_args()

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(42)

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

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    print(f"tracking uri - {mlflow.get_tracking_uri()}")
    exp = mlflow.set_experiment(experiment_name="experiment_model_register_2")
    print(f"Name - {exp.name}")
    print(f"Exp ID - {exp.experiment_id}")
    print(f"Tags - {exp.tags}")
    print(f"Lifecycle Stage - {exp.lifecycle_stage}")
    print(f"Creation Time - {exp.creation_time}")
    print(f"Artifact Location - {exp.artifact_location}")
    mlflow.start_run(run_name="run_5")
    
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
    mlflow.sklearn.log_model(sk_model=lr,name="sklearn_model_1")
    run = mlflow.active_run()

    mlflow.register_model(
        model_uri=f"runs:/{run.info.run_id}/sklearn_model_1",
        name="elastic-net-2",
        await_registration_for=30
    )
    ld = mlflow.pyfunc.load_model(
        model_uri="models:/elastic-net-2/2"
    )
    predicted_qualities = ld.predict(test_x)
    (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)
    print(f"RMSE_test: {rmse}")
    print(f"MAE_test: {mae}")
    print(f"R2_test: {r2}")


    
    print(f"active run name {run.info.run_name}")
    print(f"active run id {run.info.run_id}")
    mlflow.end_run()
    last_run = mlflow.last_active_run()
    print(f"last active run id {last_run.info.run_id}")
    print(f"last active run name {last_run.info.run_name}")
# mlflow ui --backend-store-uri ./mytracks


