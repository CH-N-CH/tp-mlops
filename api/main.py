"""API REST qui sert le classifieur de vins."""
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

VERSION = "1"
modele = joblib.load("modeles/modele_final.pkl")
app = FastAPI(title="Classifieur de vins")


class Vin(BaseModel):
    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315_of_diluted_wines: float
    proline: float


@app.get("/health")
def health():
    return {"statut": "ok", "version_modele": VERSION}


@app.post("/predict")
def predict(vin: Vin):
    X = pd.DataFrame([vin.model_dump()]).rename(columns={
        "od280_od315_of_diluted_wines": "od280/od315_of_diluted_wines"})
    proba = modele.predict_proba(X)[0]
    return {"prediction": int(modele.classes_[proba.argmax()]),
            "confiance": round(float(proba.max()), 2),
            "version_modele": VERSION}
