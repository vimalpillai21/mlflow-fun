import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://127.0.0.1:5000")
client = MlflowClient()


# run = client.create_run(
#     experiment_id="1",
#     tags={
#         "version":"v1",
#         "priority":"P1"
#     },
#     run_name="run from client"
# )

run = client.get_run("0ca73fe57983404aa96d515c4f535dcc")


print(f"Run tags: {run.data.tags}")
print(f"Eexperiment ID: {run.info.experiment_id}")
print(f"Run name: {run.info.run_name}")
print(f"Run ID: {run.info.run_id}")
print(f"Lifecycle stage: {run.info.lifecycle_stage}")
print(f"Run Status: {run.info.status}")