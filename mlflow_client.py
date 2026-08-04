import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.entities import ViewType
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()

run = client.get_run("67f3d0a9ae884da99c61d2b2def01e04")
metrics = client.get_metric_history(run.info.run_id,"rmse")

for metric in metrics:
    print(f"step: {metric.step}, timestamp: {metric.timestamp}, value: {metric.value}")


artifacts = client.list_artifacts(run.info.run_id)
for artifact in artifacts:
    print(f"artifact : {artifact.path}")
    print(f"size: {artifact.file_size}")


# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
client.set_terminated(run.info.run_id,status="FINISHED")



