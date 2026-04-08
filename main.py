from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import joblib
from pydantic import BaseModel, Field


model = joblib.load('car_price_model.pkl')
df = pd.read_csv('vehicle_price_prediction.csv')
templates = Jinja2Templates(directory="templates")
pipeline = joblib.load("car_price_model.pkl") 
# znajdź przykładowe auto i sprawdź jego prawdziwą cenę
print(df[df["make"] == "Volkswagen"][df["model"] == "Golf"].head(5)[
    ["make", "model", "year", "mileage", "engine_hp", "price"]
])

class CarInput(BaseModel):
    make:         str
    model_name:   str = Field(alias="model")  # JSON przyjmuje "model", w kodzie używasz model_name
    year:         int
    mileage:      int
    engine_hp:    int
    transmission: str
    fuel_type:    str
    drivetrain:   str
    body_type:    str
    owner_count:  int
    condition:    str

    model_config = {"populate_by_name": True}

options = {
    "make":         sorted(df["make"].unique().tolist()),
    "model":        sorted(df["model"].unique().tolist()),
    "fuel_type":    sorted(df["fuel_type"].unique().tolist()),
    "transmission": sorted(df["transmission"].unique().tolist()),
    "drivetrain":   sorted(df["drivetrain"].unique().tolist()),
    "body_type":    sorted(df["body_type"].unique().tolist()),
    "condition":    sorted(df["condition"].unique().tolist()),
    "year":         sorted(df["year"].unique().tolist(), reverse=True),  # nowsze lata pierwsze
}


app = FastAPI()


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={
    "options": options,
    })

@app.post("/predict")
async def predict(car: CarInput):
    data = car.model_dump(by_alias=True)
    df_input = pd.DataFrame([data])
    price = pipeline.predict(df_input)[0]
    return {"predicted_price": round(float(price), 2)}