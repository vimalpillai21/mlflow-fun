import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

experiment_id = "1"

client.rename_experiment("1","hello there")
exp = client.get_experiment_by_name("hello there")

print(f"ID: {exp.experiment_id}")
print(f"Name: {exp.name}")
print(f"Artifact Location: {exp.artifact_location}")
print(f"Lifecycle Stage: {exp.lifecycle_stage}")
print(f"Tags: {exp.tags}")
