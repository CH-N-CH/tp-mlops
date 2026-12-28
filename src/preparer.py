"""Produit le jeu de donnees Wine de reference : data/vins.csv."""
from pathlib import Path

from sklearn.datasets import load_wine

SORTIE = Path("data/vins.csv")


def main():
    wine = load_wine(as_frame=True)
    df = wine.frame.rename(columns={"target": "classe"})
    SORTIE.parent.mkdir(exist_ok=True)
    df.to_csv(SORTIE, index=False)
    print(f"{SORTIE} : {df.shape[0]} lignes, {df.shape[1]} colonnes")


if __name__ == "__main__":
    main()
