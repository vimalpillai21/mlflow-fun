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

client.set_model_version_tag(
    name="linear_regression_model",
    version="1",
    key="framework",
    value="pytorch"
)

client.set_model_version_tag(
    name="linear_regression_model",
    version="1",
    key="datatype",
    value="float"
)

client.update_model_version(
    name="linear_regression_model",
    version="1",
    description="Second Elastic Net model"
)

# client.transition_model_version_stage(
#     name="linear_regression_model",
#     version="1",
#     stage="Staging",
#     archive_existing_versions=False
# )

client.set_registered_model_alias(
    name="linear_regression_model",
    version=1,
    alias="champion"
)


# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
# client.set_terminated(run.info.run_id,status="FINISHED")



