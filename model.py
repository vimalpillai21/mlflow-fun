import mlflow
import joblib

class SklearnWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        artifacts_name = context.model_config.get("artifacts_name")
        self.sklearn_model = joblib.load(context.artifacts[artifacts_name])
    def predict(self,context, model_input):
        return self.sklearn_model.predict(model_input.values)

mlflow.models.set_model(SklearnWrapper())