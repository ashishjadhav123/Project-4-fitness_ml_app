import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(title="Smart Fitness & Nutrition Tracker API", version="1.0")

# 1. Locate and load our trained pipeline models on startup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG_MODEL_PATH = os.path.join(BASE_DIR, "models", "regressor.joblib")
CLF_MODEL_PATH = os.path.join(BASE_DIR, "models", "classifier.joblib")

if not os.path.exists(REG_MODEL_PATH) or not os.path.exists(CLF_MODEL_PATH):
    raise RuntimeError("Model artifacts missing! Ensure joblib files exist in backend/models/")

reg_pipeline = joblib.load(REG_MODEL_PATH)
clf_pipeline = joblib.load(CLF_MODEL_PATH)

# 2. Define Request Schema using Pydantic
class FitnessInput(BaseModel):
    Age: int = Field(..., ge=18, le=100, description="Age in years")
    Body_Weight_KG: float = Field(..., ge=30.0, le=200.0, description="Weight in kilograms")
    Height_CM: float = Field(..., ge=100.0, le=250.0, description="Height in centimeters")
    Active_Hours_Per_Week: float = Field(..., ge=0.0, le=24.0, description="Weekly physical activity hours")
    Training_Style: str = Field(..., description="Must be 'Cardio', 'Hypertrophy', or 'Strength'")

# 3. Health check root route
@app.get("/")
def read_root():
    return {"status": "healthy", "message": "Fitness & Nutrition Prediction API is online"}


# 4. Main prediction endpoint
@app.post("/predict")
def predict_fitness_metrics(data: FitnessInput):
    try:
        # Convert incoming data into a DataFrame with the exact columns our pipeline expects
        input_dict = data.model_dump()
        input_df = pd.DataFrame([input_dict])

        # Run inferences through the loaded pipelines
        predicted_calories = reg_pipeline.predict(input_df)[0]
        predicted_tier = clf_pipeline.predict(input_df)[0]

        # Return response payload
        return {
            "predicted_maintenance_calories": int(round(predicted_calories)),
            "predicted_fitness_tier": str(predicted_tier)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")