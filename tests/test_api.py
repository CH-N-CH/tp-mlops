"""Tests de l'API du classifieur de vins."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
VIN = json.loads(Path("vin.json").read_text())


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["statut"] == "ok"


def test_prediction_valide():
    r = client.post("/predict", json=VIN)
    assert r.status_code == 200
    assert r.json()["prediction"] in (0, 1, 2)
    assert 0 <= r.json()["confiance"] <= 1


def test_vin_connu():
    r = client.post("/predict", json=VIN)
    assert r.json()["prediction"] == 0


def test_requete_incomplete():
    r = client.post("/predict", json={"alcohol": 14.23})
    assert r.status_code == 422
