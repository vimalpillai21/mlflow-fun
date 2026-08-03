import mlflow

entry_point = "ElasticNet"
parameters = {
    "alpha": 0.4,
    "l1_ratio": 0.4
}
experiment_name = "exp project 5"
env = "local"

mlflow.projects.run(
    uri=".",
    entry_point=entry_point,
    parameters=parameters,
    experiment_name=experiment_name,
    env_manager=env
)

# export MLFLOW_TRACKING_URI=http://127.0.0.1:5000