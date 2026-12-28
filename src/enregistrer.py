"""Inscrit le meilleur modele au registre MLflow avec l'alias champion."""
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

NOM = "classifieur-vins"


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    res = json.loads(Path("metriques.json").read_text())
    version = mlflow.register_model(f"runs:/{res['run_id']}/model", NOM)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(NOM, "champion", version.version)

    # controle : on recharge le modele par son alias
    modele = mlflow.sklearn.load_model(f"models:/{NOM}@champion")
    X = pd.read_csv("data/vins.csv").drop(columns="classe")
    print(f"{NOM} version {version.version} -> @champion")
    print("Predictions de controle :", modele.predict(X.head(3)).tolist())


if __name__ == "__main__":
    main()
