from datetime import date
from pathlib import Path
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

B = joblib.load(Path(__file__).resolve().parent.parent / "weather_model.pkl")
app = FastAPI(title="Pakistan Weather Predictor")

class Input(BaseModel):
    city: str
    date: date                  # the day the readings were taken
    values: dict[str, float]    # today's readings, see GET /

@app.get("/")
def info():
    return {"cities": B["cities"], "required_values": B["num_features"]}

@app.post("/predict")
def predict(x: Input):
    if x.city not in B["cities"]:
        raise HTTPException(422, "Unknown city")
    missing = [c for c in B["num_features"] if c not in x.values]
    if missing:
        raise HTTPException(422, f"Missing values: {missing}")
    doy = x.date.timetuple().tm_yday
    row = {**x.values, B["city_col"]: x.city,
           "day_sin": np.sin(2*np.pi*doy/365.25), "day_cos": np.cos(2*np.pi*doy/365.25)}
    y = B["model"].predict(pd.DataFrame([row])[B["features"]])[0]
    return {"city": x.city, "next_day_temperature": round(float(y), 2)}
