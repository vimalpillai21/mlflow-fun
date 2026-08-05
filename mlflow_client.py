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

# mv = client.get_model_version(
#     name="linear_regression_model",
#     version="1"
# )
# print(f"name: {mv.name}")
# print(f"version: {mv.version}")
# print(f"tags: {mv.tags}")
# print(f"description: {mv.description}")
# print(f"stage: {mv.current_stage}")
# print(f"aliases: {mv.aliases}")

# mvs = client.search_model_versions(
#     filter_string="tags.`framework` = 'pytorch'",
#     max_results=10,
#     order_by=["name ASC"]
# )

# mvs = client.search_model_versions(
#     filter_string="name = 'lr-model'",
#     max_results=10,
#     order_by=["name ASC"]
# )


# for mv in mvs:
#     print(f"name: {mv.name}, tags: {mv.tags}")



client.transition_model_version_stage( # --> deprecated func
    name="lr-model",
    version="1",
    stage="Archived",
    archive_existing_versions=False
)

client.delete_model_version(
    name="lr-model",
    version="1"
)


# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
# client.set_terminated(run.info.run_id,status="FINISHED")



