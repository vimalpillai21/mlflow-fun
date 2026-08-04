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

# client.create_registered_model(
#     name="linear_regression_model",
#     tags={
#         "framework": "sklearn",
#         "model": "ElasticNet"
#     },
#     description="Elastic Net model trained on wine quality dataset"
# )

client.create_model_version(
    name="linear_regression_model",
    source="runs:/64daf201eace49eebd694a9a585c09f0/lr_model",
    tags={
        "framework":"sklearn",
        "hyperparameters": "Alpha and l1_ratio parameters"
    },
    description="A second linear regression model trained with alpha and l1_ratio parameters"
)



# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
# client.set_terminated(run.info.run_id,status="FINISHED")



