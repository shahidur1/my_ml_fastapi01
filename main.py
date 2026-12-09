from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI(title="Iris Species Predictor")

# Load the model once at startup
model = joblib.load("model.joblib")
class_names = ["setosa", "versicolor", "virginica"]

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def home():
    return {"status": "ML API is running. Go to /docs to test."}

@app.post("/predict")
def predict(features: IrisFeatures):
    data = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]]
    prediction = model.predict(data)[0]
    return {
        "prediction_id": int(prediction),
        "species": class_names[prediction]
    }
