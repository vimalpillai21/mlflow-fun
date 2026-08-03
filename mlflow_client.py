import mlflow
from mlflow import MlflowClient
from mlflow.entities import ViewType

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

# experiments = client.search_experiments(view_type=ViewType.ALL)


# experiments = client.search_experiments(view_type=ViewType.ACTIVE_ONLY,
                                    #    order_by=["experiment_id ASC"])

# experiments = client.search_experiments(view_type=ViewType.ALL,
#                                         filter_string="name = 'hello there'",
#                                         order_by=["experiment_id ASC"])

experiments = client.search_experiments(view_type=ViewType.ALL,
                                        filter_string="tags.`version` = 'v1' AND tags.`framework` = 'sklearn'",
                                        order_by=["experiment_id ASC"])


# print(experiments)
# print(type(experiments))

for exp in experiments:
    print(f"ID - {exp.experiment_id}, Name - {exp.name}")