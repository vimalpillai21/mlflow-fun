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
from pathlib import Path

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

    data = pd.read_csv("data/winequality-red.csv",sep=";", index_col=False)
    train, test = train_test_split(data)
    train_x = train.drop(["quality"],axis=1)
    train_y = train[["quality"]]
    test_x = test.drop(["quality"],axis=1)
    test_y = test[["quality"]]

    alpha = args.alpha
    l1_ratio = args.l1_ratio

    mlflow.set_tracking_uri("")
    print(f"mlflow tracking uri - {mlflow.get_tracking_uri()}")
    exp_id = mlflow.create_experiment(name="experiment_4",tags={
        "version": "v1",
        "priority": "p1"
    },
    artifact_location=Path.cwd().joinpath("myartifacts").as_uri()
    )
    exp = mlflow.get_experiment(experiment_id=exp_id)
    print(f"Name - {exp.name}")
    print(f"Exp ID: {exp.experiment_id}")
    print(f"Tags: {exp.tags}") 
    print(f"Artifact Location: {exp.artifact_location}")   
    print(f"Lifecycle Stage: {exp.lifecycle_stage}")
    print(f"Creation Time: {exp.creation_time}")
    with mlflow.start_run(experiment_id=exp.experiment_id):

        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x,train_y)

        predicted_qualities = lr.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, predicted_qualities)

        print(f"Elasticnet model (alpha={alpha}, l1_ratio={l1_ratio})")
        print(f"RMSE: {rmse}")
        print(f"MAE: {mae}")
        print(f"R2: {r2}")
        mlflow.log_param("alpha",alpha)
        mlflow.log_param("l1_ratio",l1_ratio)
        mlflow.log_metric("rmse",rmse)
        mlflow.log_metric("mae",mae)
        mlflow.log_metric("r2",r2)
        mlflow.sklearn.log_model(lr,"sk_model")    
        
        
# mlflow ui --backend-store-uri ./mytracks


