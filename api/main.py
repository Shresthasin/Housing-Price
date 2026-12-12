from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .llm import make_explanation

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "price_model.joblib"
DATA_PATH = ROOT / "data" / "processed" / "houses_clean.csv"

# Load once at startup, not on every request
artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
choices = artifact["choices"]
explain = artifact["explain"]
houses = pd.read_csv(DATA_PATH)

LABELS = {
    "log_aana": "land area", "road_width": "road width", "bedrooms": "bedrooms",
    "bathrooms": "bathrooms", "floors": "floors", "parking": "parking",
    "city": "city", "neighborhood": "neighborhood", "road_type": "road type", "face": "facing direction",
}

app = FastAPI(title="Kathmandu Valley House Price Estimator", version="1.0")


class HouseInput(BaseModel):
    land_aana: float = Field(..., gt=0, le=100,
                             description="Land area in aana")
    city: str
    neighborhood: str
    face: str = "East"
    road_type: str = "Unknown"
    road_width_ft: Optional[float] = Field(None, ge=3, le=100)
    bedrooms: Optional[int] = Field(None, ge=1, le=15)
    bathrooms: Optional[int] = Field(None, ge=1, le=12)
    floors: Optional[float] = Field(None, ge=1, le=6)
    parking: Optional[int] = Field(None, ge=0, le=12)


class Driver(BaseModel):
    feature: str
    value: str
    effect_pct: float


class Comparable(BaseModel):
    price_npr: int
    land_aana: float
    neighborhood: str
    bedrooms: Optional[int] = None
    road_width_ft: Optional[float] = None


class Prediction(BaseModel):
    estimate_npr: int
    low_npr: int
    high_npr: int
    reference_price_npr: int
    house_text: str
    drivers: list[Driver]
    comparables: list[Comparable]
    notes: list[str]


class Explained(BaseModel):
    prediction: Prediction
    explanation: str
    source: str


def _check(value: str, field: str) -> str:
    """Match text ignoring case and spaces, and return the exact trained label."""
    lookup = {c.lower(): c for c in choices[field]}
    key = value.strip().lower()
    if key not in lookup:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown {field} '{value}'. Valid: {choices[field]}",
        )
    return lookup[key]


def _drivers(X, shown):
    """Effect of each feature vs the typical listing (linear model, so exact)."""
    xt = pipeline.named_steps["prep"].transform(X)[0]
    contrib = explain["coef"] * (xt - explain["ref_mean"])
    by_group = {}
    for g, c in zip(explain["groups"], contrib):
        by_group[g] = by_group.get(g, 0.0) + float(c)
    out = [
        Driver(feature=LABELS[g], value=shown[g],
               effect_pct=round((np.exp(v) - 1) * 100, 1))
        for g, v in by_group.items()
        if shown[g] != "not provided"   # nothing to explain for blank inputs
    ]
    return sorted(out, key=lambda d: abs(d.effect_pct), reverse=True)


def _comparables(city, neighborhood, land_aana, k=3):
    """The k listings in the same area with the closest plot size."""
    pool = houses[houses["city"] == city]
    same = pool[pool["neighborhood"] ==
                neighborhood] if neighborhood != "other" else pool
    if len(same) < k:
        same = pool
    gap = (np.log(same["land_aana"]) - np.log(land_aana)).abs()
    near = same.loc[gap.nsmallest(k).index]
    out = []
    for _, r in near.iterrows():
        out.append(Comparable(
            price_npr=int(r["price"]),
            land_aana=round(float(r["land_aana"]), 1),
            neighborhood=str(r["neighborhood"]),
            bedrooms=None if pd.isna(r["bedrooms"]) else int(r["bedrooms"]),
            road_width_ft=None if pd.isna(r["road_width_ft"]) else round(
                float(r["road_width_ft"]), 1),
        ))
    return out


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/choices")
def get_choices():
    return choices


@app.post("/predict", response_model=Prediction)
def predict(house: HouseInput):
    notes = []
    city = _check(house.city, "city")
    road_type = _check(house.road_type, "road_type")
    face = _check(house.face, "face")

    neighborhood = house.neighborhood.strip().lower()
    if neighborhood not in choices["neighborhood"]:
        notes.append(
            f"Neighborhood '{house.neighborhood}' not in training data; treated as 'other'.")
        neighborhood = "other"

    if city == "Bhaktapur":
        notes.append(
            "Bhaktapur has few training listings (25); this estimate is less reliable.")
    if house.land_aana > 30:
        notes.append(
            "Very large plot compared with most training data; estimate is less reliable.")

    # Same preparation as in training
    row = {
        "log_aana": float(np.log(house.land_aana)),
        "road_width_ft": np.nan if house.road_width_ft is None else house.road_width_ft,
        "road_width_missing": int(house.road_width_ft is None),
        "bedrooms": np.nan if house.bedrooms is None else house.bedrooms,
        "bathrooms": np.nan if house.bathrooms is None else house.bathrooms,
        "floors": np.nan if house.floors is None else house.floors,
        "parking": np.nan if house.parking is None else house.parking,
        "city": city,
        "neighborhood": neighborhood,
        "road_type": road_type,
        "face": face,
    }
    X = pd.DataFrame([row])[artifact["num_cols"] + artifact["cat_cols"]]
    estimate = float(np.exp(pipeline.predict(X)[0]))

    def _txt(v, unit=""):
        return "not provided" if v is None else f"{v:g}{unit}"

    shown = {
        "log_aana": f"{house.land_aana:g} aana",
        "road_width": _txt(house.road_width_ft, " ft"),
        "bedrooms": _txt(house.bedrooms),
        "bathrooms": _txt(house.bathrooms),
        "floors": _txt(house.floors),
        "parking": _txt(house.parking),
        "city": city, "neighborhood": neighborhood,
        "road_type": road_type, "face": face,
    }

    return Prediction(
        estimate_npr=round(estimate),
        low_npr=round(estimate * artifact["low_factor"]),
        high_npr=round(estimate * artifact["high_factor"]),
        reference_price_npr=round(
            float(np.exp(explain["reference_log_price"]))),
        house_text=f"{shown['log_aana']} plot in {neighborhood}, {city}",
        drivers=_drivers(X, shown),
        comparables=_comparables(city, neighborhood, house.land_aana),
        notes=notes,
    )


@app.post("/explain", response_model=Explained)
def explain_price(house: HouseInput):
    prediction = predict(house)
    text, source = make_explanation(prediction)
    return Explained(prediction=prediction, explanation=text, source=source)
