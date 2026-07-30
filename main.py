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

from mlflow.models.signature import ModelSignature
from mlflow.types.schema import Schema, ColSpec

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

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

    exp = mlflow.set_experiment(experiment_name="experiment_21")
    print("First Experiment Elastic Net")
    print(f"Name - {exp.name}")
    print(f"Exp ID - {exp.experiment_id}")
    print(f"Tags - {exp.tags}")
    print(f"Lifecycle Stage - {exp.lifecycle_stage}")
    print(f"Creation Time - {exp.creation_time}")
    print(f"Artifact Location - {exp.artifact_location}")

    mlflow.start_run(run_name="run_21", experiment_id=exp.experiment_id)

    mlflow.set_tag("release.version","v1")
    tags = {
        "engineering": "ML Platform",
        "release.candidate": "hello",
        "release.ver": "v5"
    }
    mlflow.set_tags(tags)

    mlflow.sklearn.autolog(
        log_input_examples=False,
        log_model_signatures=False,
        log_models=False
    )
    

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

    input_data = [
        {"name": "fixed acidity", "type": "double"},
        {"name": "volatile acidity", "type": "double"},
        {"name": "citric acid", "type": "double"},
        {"name": "residual sugar","type": "double"},
        {"name": "chlorides", "type": "double"},
        {"name": "free sulfur dioxide", "type": "double"},
        {"name": "total sulfur dioxide", "type": "double"},
        {"name": "density", "type": "double"},
        {"name": "pH", "type": "double"},
        {"name": "sulphates", "type": "double"},
        {"name": "alcohol", "type": "double"},
        # {"name": "quality","type": "double"}
    ]

    output_data = [{"type":"long"}]
    data_columns = list(data.columns)
    data_columns.remove("quality")
    input_example = {
        col: train[col].values[:5] for col in data_columns
    }

    input_schema = Schema([ColSpec(col["type"],col["name"]) for col in input_data])
    output_schema = Schema([ColSpec(col["type"]) for col in output_data])
    model_signature = ModelSignature(inputs=input_schema, outputs=output_schema)
    mlflow.sklearn.log_model(lr,"mymodel",signature=model_signature, input_example=input_example)
    print(f"model artifact uri - {mlflow.get_artifact_uri('mymodel')}")


    mlflow.log_artifact("data/winequality-red.csv")

    mlflow.end_run()
    last_run = mlflow.last_active_run()
    print(f"last active run id {last_run.info.run_id}")
    print(f"last active run name {last_run.info.run_name}")




# mlflow ui --backend-store-uri ./mytracks


