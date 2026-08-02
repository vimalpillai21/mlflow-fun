import mlflow
import joblib
from mlflow.models import ModelConfig

model_config = ModelConfig(development_config={"artifacts_name":"sklearn_model"})



class SklearnWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.artifacts_name = model_config.get("artifacts_name")
    def load_context(self, context):
        self.sklearn_model = joblib.load(context.artifacts[self.artifacts_name])
    def predict(self,context, model_input):
        return self.sklearn_model.predict(model_input.values)

mlflow.models.set_model(SklearnWrapper())