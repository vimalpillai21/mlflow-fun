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

print(f"Run tags: {run.data.tags}")
print(f"Experiment ID: {run.info.experiment_id}")
print(f"Run Name: {run.info.run_name}")
print(f"Run ID: {run.info.run_id}")
print(f"Lifecycle stage: {run.info.lifecycle_stage}")
print(f"Run status: {run.info.status}")

# client.delete_run("67f3d0a9ae884da99c61d2b2def01e04")
client.restore_run("67f3d0a9ae884da99c61d2b2def01e04")
run = client.get_run("67f3d0a9ae884da99c61d2b2def01e04")

print(f"Run tags: {run.data.tags}")
print(f"Experiment ID: {run.info.experiment_id}")
print(f"Run Name: {run.info.run_name}")
print(f"Run ID: {run.info.run_id}")
print(f"Lifecycle stage: {run.info.lifecycle_stage}")
print(f"Run status: {run.info.status}")


# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
# client.set_terminated(run.info.run_id,status="FINISHED")



