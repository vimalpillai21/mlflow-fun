import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client =MlflowClient()

experiment_id =client.create_experiment(
    name="project exp 1",
    tags={
        "version": "v1",
        "priority": "p1"
    }
)

print(f"Experiment ID - {experiment_id}")