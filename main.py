from fastapi import FastAPI 
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from typing import Literal
app = FastAPI(
    title="Predictive Maintenance API",
    description="API for predicting industrial machine failures",
    version="1.0.0"  
)
model = joblib.load("predictive_maintenance_pipeline.pkl")

class MachineData(BaseModel):
    Type: Literal["L", "M", "H"]
    air_temperature: float = Field(gt=0)
    process_temperature: float = Field(gt=0)
    rotational_speed: int = Field(gt=0)
    torque: float = Field(gt=0)
    tool_wear: int = Field(ge=0, le=300)
    
@app.get("/")
def home():
    return {
        "message": "Welcome to Predictive Maintenance API"
    }

@app.post("/predict")
def predict_failure(data: MachineData):

    input_data = pd.DataFrame([{
        "Type": data.Type,
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        status = "Potential machine failure"
    else:
        status = "No machine failure predicted"

    return {
        "prediction": int(prediction),
        "status": status,
        "failure_probability": round(float(probability), 4)
    }