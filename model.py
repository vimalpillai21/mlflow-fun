import mlflow
import joblib

class SklearnWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.sklearn_model = joblib.load(context.artifacts["sklearn_model"])
    def predict(self,context, model_input):
        return self.sklearn_model.predict(model_input.values)

mlflow.models.set_model(SklearnWrapper())