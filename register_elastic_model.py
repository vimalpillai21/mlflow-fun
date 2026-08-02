import pickle
import mlflow
import mlflow.sklearn


filename = "elastic-net-regression.pkl"
loaded_model = pickle.load(open(filename,"rb"))

mlflow.set_tracking_uri("http://127.0.0.1:5000")
exp = mlflow.set_experiment(experiment_name="experiment_register_outside")
mlflow.start_run()
mlflow.sklearn.log_model(
    loaded_model,
    name="model",
    serialization_format="cloudpickle",
    registered_model_name="model_outside"
)
mlflow.end_run()