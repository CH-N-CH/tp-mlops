"""Controle qualite du jeu de donnees. Code de sortie 1 si un controle echoue."""
import sys

import pandas as pd
from sklearn.datasets import load_wine

COLONNES = list(load_wine().feature_names) + ["classe"]
LIGNES_MIN = 100
TAUX_NULS_MAX = 0.05


def controler(df):
    manquantes = [c for c in COLONNES if c not in df.columns]
    if manquantes:
        return [f"colonnes manquantes : {manquantes}"]

    erreurs = []
    if len(df) < LIGNES_MIN:
        erreurs.append(f"seulement {len(df)} lignes (minimum {LIGNES_MIN})")
    for col in COLONNES:
        taux = df[col].isna().mean()
        if taux > TAUX_NULS_MAX:
            erreurs.append(f"{col} : {taux:.0%} de valeurs manquantes")
        if (df[col] < 0).any():
            erreurs.append(f"{col} : valeurs negatives")
    if not set(df["classe"].dropna()) <= {0, 1, 2}:
        erreurs.append("classe inconnue")
    return erreurs


def main():
    chemin = sys.argv[1] if len(sys.argv) > 1 else "data/vins.csv"
    erreurs = controler(pd.read_csv(chemin))
    if erreurs:
        for erreur in erreurs:
            print(f"ERREUR QUALITE : {erreur}")
        sys.exit(1)
    print("QUALITE OK : les donnees sont valides")


if __name__ == "__main__":
    main()
