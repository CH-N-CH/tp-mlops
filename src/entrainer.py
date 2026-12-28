"""Entraine plusieurs forets aleatoires et garde la meilleure."""
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split


def main():
    p = yaml.safe_load(Path("params.yaml").read_text())["entrainement"]
    df = pd.read_csv("data/vins.csv")
    X, y = df.drop(columns="classe"), df["classe"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=p["test_size"], stratify=y, random_state=p["graine"])

    meilleur = None
    for n in p["n_estimators"]:
        for d in p["max_depth"]:
            modele = RandomForestClassifier(
                n_estimators=n, max_depth=d, random_state=p["graine"])
            cv = cross_val_score(modele, X_train, y_train, cv=5).mean()
            modele.fit(X_train, y_train)
            res = {"n_estimators": n, "max_depth": d,
                   "acc_train": modele.score(X_train, y_train),
                   "acc_test": modele.score(X_test, y_test),
                   "cv_mean": cv}
            print(f"rf-{n}-{d} : train={res['acc_train']:.3f} "
                  f"test={res['acc_test']:.3f} cv={cv:.3f}")
            # meilleur cv, puis modele le plus simple
            cle = (round(cv, 6), -n, -d)
            if meilleur is None or cle > meilleur[0]:
                meilleur = (cle, modele, res)

    _, modele, res = meilleur
    Path("modeles").mkdir(exist_ok=True)
    joblib.dump(modele, "modeles/modele_final.pkl")
    Path("metriques.json").write_text(json.dumps(res, indent=2))
    print(f"Meilleur : n_estimators={res['n_estimators']}, "
          f"max_depth={res['max_depth']}, cv={res['cv_mean']:.3f}")


if __name__ == "__main__":
    main()
