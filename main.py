import logging
import warnings
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet, Ridge, Lasso
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from mlflow.models.signature import ModelSignature, infer_signature
from mlflow.models import make_metric
from mlflow.types.schema import Schema, ColSpec
from sklearn.dummy import DummyRegressor
from mlflow.models import MetricThreshold


import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

import sklearn
import cloudpickle
import joblib



logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, required=False, default=0.7)
parser.add_argument("--l1_ratio", type=float, required=False, default=0.7)

args = parser.parse_args()

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

class SklearnWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, artifacts_name):
        self.artifacts_name = artifacts_name
    def load_context(self, context):
        self.sklearn_model = joblib.load(context.artifacts[self.artifacts_name])
    def predict(self, context, model_input):
        return self.sklearn_model.predict(model_input.values)

def squared_diff_plus_one(eval_df, _builtin_metrics):
        return np.sum(np.abs(eval_df["prediction"] - eval_df["target"] + 1) ** 2)

def sum_on_target_divided_by_two(_eval_df, builtin_metrics):
    return builtin_metrics["sum_on_target"] / 2

def prediction_target_scatter(eval_df,_builtin_metrics, artifacts_dir):
    plt.scatter(eval_df["target"],eval_df["prediction"])
    plt.xlabel("Target")
    plt.ylabel("Prediction")
    plt.title("Target vs Prediction")
    plot_path = os.path.join(artifacts_dir,"example_scatter_plot.png")
    plt.savefig(plot_path)
    return {"example_scatter_plot_artifact": plot_path}

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(42)

    data = pd.read_csv("data/winequality-red.csv",sep=";", index_col=False)
    train, test = train_test_split(data)
    train_x = train.drop(["quality"],axis=1)
    train_y = train[["quality"]]
    test_x = test.drop(["quality"],axis=1)
    test_y = test[["quality"]]
    if not os.path.exists("datatwo"):
        os.mkdir("datatwo")
    data.to_csv("datatwo/winequality-red.csv")
    train.to_csv("datatwo/train.csv")
    test.to_csv("datatwo/test.csv")

    alpha = args.alpha
    l1_ratio = args.l1_ratio
    last_run = mlflow.last_active_run()
    if last_run:
        print(f"last active run id - {last_run.info.run_id}")
        print(f"last active run name - {last_run.info.run_name}")

    mlflow.set_tracking_uri("")
    print(f"tracking uri - {mlflow.get_tracking_uri()}")

    exp = mlflow.set_experiment(experiment_name="experiment_model_evaluate_3")
    print("First Experiment Elastic Net")
    print(f"Name - {exp.name}")
    print(f"Exp ID - {exp.experiment_id}")
    print(f"Tags - {exp.tags}")
    print(f"Lifecycle Stage - {exp.lifecycle_stage}")
    print(f"Creation Time - {exp.creation_time}")
    print(f"Artifact Location - {exp.artifact_location}")
    conda_env = {
        "channels": ["defaults"],
        "dependencies": [
            "python={}".format(3.10),
            "pip",
            {
                "pip": [
                    "mlflow=={}".format(mlflow.__version__),
                    "scikit-learn=={}".format(sklearn.__version__),
                    "cloudpickle=={}".format(cloudpickle.__version__),
                ],
            },
        ],
        "name": "sklearn_env",
    }
    squared_diff_plus_one_metric = make_metric(
            eval_fn=squared_diff_plus_one,
            greater_is_better=False,
            name="squared diff plus one"
        )
    
    sum_on_target_divided_by_two_metric = make_metric(
        eval_fn=sum_on_target_divided_by_two,
        greater_is_better=False,
        name="sum on target divided by two"
    )

    


    thresholds = {
        "mean_squared_error": MetricThreshold(
            threshold=0.65,
            min_absolute_change=0.001,
            min_relative_change=0.005,
            greater_is_better=False
        )
    }

    mlflow.start_run(run_name="run_13", experiment_id=exp.experiment_id)

    mlflow.set_tag("release.version","v1")
    tags = {
        "engineering": "ML Platform",
        "release.candidate": "hello",
        "release.ver": "v5"
    }
    mlflow.set_tags(tags)

    mlflow.sklearn.autolog(
        log_datasets=False,
        log_input_examples=False,
        log_model_signatures=False,
        log_models=False
    )
    

    
    with mlflow.start_run(run_name="elasticnet", nested=True):
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x,train_y)

        predicted_qualities = lr.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, predicted_qualities)

        print(f"Elasticnet model (alpha={alpha}, l1_ratio={l1_ratio})")
        print(f"RMSE: {rmse}")
        print(f"MAE: {mae}")
        print(f"R2: {r2}")

        run = mlflow.active_run()
        print(f"active run name {run.info.run_name}")
        print(f"active run id {run.info.run_id}")
        artifact_uri = mlflow.get_artifact_uri()
        print(f"artifact uri - {artifact_uri}")

        sklearn_model_path = "sklearn_model.pkl"
        joblib.dump(lr,sklearn_model_path)
        artifacts = {
            "sklearn_model": sklearn_model_path,
            "data": "datatwo/"
        }

        model_info = mlflow.pyfunc.log_model(
                await_registration_for=30,
                artifact_path="sklearn_mlflow_pyfunc",
                artifacts=artifacts,
                python_model=SklearnWrapper("sklearn_model"),
                conda_env=conda_env,
                code_paths=["main.py"]
            )
        result = mlflow.evaluate(
                model=model_info.model_uri,
                data=test,
                targets="quality",
                model_type="regressor",
                evaluators=["default"],
                extra_metrics=[
                    squared_diff_plus_one_metric,
                    sum_on_target_divided_by_two_metric
                ],
            )

    with mlflow.start_run(run_name="baseline",nested=True) as baseline_run: 
        baseline_model = DummyRegressor()
        baseline_model.fit(train_x,train_y)
        baseline_predicted_qualities = baseline_model.predict(test_x)
        bl_rmse, bl_mae, bl_r2 = eval_metrics(test_y, baseline_predicted_qualities)

        print(f"Baseline Dummy model")
        print(f"Baseline RMSE: {bl_rmse}")
        print(f"Baseline MAE: {bl_mae}")
        print(f"Baseline R2: {bl_r2}")

        mlflow.log_metrics({
            "baseline_rmse": bl_rmse,
            "baseline_mae": bl_mae,
            "baseline_r2": bl_r2
        })

        baseline_sklearn_model_path = "baseline_sklearn_model.pkl"
        joblib.dump(baseline_model, baseline_sklearn_model_path)
        baseline_artifacts = {
            "baseline_sklearn_model": baseline_sklearn_model_path
        }

        baseline_model_info = mlflow.pyfunc.log_model(
            artifact_path = "baseline_sklearn_mlflow_pyfunc",
            python_model=SklearnWrapper("baseline_sklearn_model"),
            artifacts=baseline_artifacts,
            code_paths=["main.py"],
            conda_env=conda_env
        )


        baseline_result = mlflow.evaluate(
                model=baseline_model_info.model_uri,
                data=test,
                targets="quality",
                model_type="regressor",
                evaluators=["default"],
                extra_metrics=[
                    squared_diff_plus_one_metric,
                    sum_on_target_divided_by_two_metric
                ],
                custom_artifacts=[
                    prediction_target_scatter
                ]
            )
 
    try:
        mlflow.validate_evaluation_results(
            candidate_result=result,
            baseline_result=baseline_result,
            validation_thresholds=thresholds
        )
    except mlflow.MlflowException as e:
        print(f"Model validation failed - {e}")
        
    

    

    artifact_uri = mlflow.get_artifact_uri()
    print(f"artifact uri - {artifact_uri}")

    mlflow.end_run()
    last_run = mlflow.last_active_run()
    print(f"last active run id {last_run.info.run_id}")
    print(f"last active run name {last_run.info.run_name}")




# mlflow ui --backend-store-uri ./mytracks


