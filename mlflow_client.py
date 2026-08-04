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


runs = client.search_runs(
    experiment_ids=["0","1"],
    run_view_type=ViewType.ALL,
    order_by=["run_id ASC"],
    filter_string="run_name = 'ml run 1 updated'"
)

for run in runs:
    print(f"Rund ID: {run.info.run_id}, Run Name: {run.info.run_name}")



# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
# client.set_terminated(run.info.run_id,status="FINISHED")



