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



run = client.create_run(
    experiment_id="1",
    tags={
        "version":"v1",
        "priority":"P1"
    },
    run_name="ml run 2"
)

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

np.random.seed(42)

data = pd.read_csv("data/winequality-red.csv",sep=";", index_col=False)
train, test = train_test_split(data)
train_x = train.drop(["quality"],axis=1)
train_y = train[["quality"]]
test_x = test.drop(["quality"],axis=1)
test_y = test[["quality"]]

alpha = 0.4
l1_ratio = 0.4

lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
lr.fit(train_x,train_y)

predicted_qualities = lr.predict(test_x)
(rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

joblib.dump(lr,"linear_regression.pkl")

client.log_param(run.info.run_id,"alpha",alpha)
client.log_param(run.info.run_id,"l1_ratio",l1_ratio)
client.log_metric(run.info.run_id,"rmse",rmse)
client.log_metric(run.info.run_id,"mae",mae)
client.log_metric(run.info.run_id,"r2",r2)

client.log_artifact(run.info.run_id,"linear_regression.pkl")
client.log_artifact(run.info.run_id,"data/winequality-red.csv")


print(f"Elasticnet model (alpha={alpha}, l1_ratio={l1_ratio})")
print(f"RMSE: {rmse}")
print(f"MAE: {mae}")
print(f"R2: {r2}")

# client.update_run(run.info.run_id,status="FINISHED",name="ml run 1 updated")
client.set_terminated(run.info.run_id,status="KILLED")



