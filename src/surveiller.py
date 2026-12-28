"""Compare un lot a la reference (PSI et KS). Code 0 : rien, 2 : derive."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def psi(ref, lot):
    bornes = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    bornes[0], bornes[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(ref, bornes)[0] / len(ref), 1e-4, None)
    q = np.clip(np.histogram(lot, bornes)[0] / len(lot), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


ref = pd.read_csv("data/vins.csv").drop(columns="classe")
lot = pd.read_csv(sys.argv[1])
derives = []
print(f"{'variable':30} {'PSI':>6} {'KS':>6} {'p-value':>9}")
for col in ref.columns:
    score = psi(ref[col], lot[col])
    ks = ks_2samp(ref[col], lot[col])
    alerte = score > 0.25 or ks.pvalue < 0.01
    if alerte:
        derives.append(col)
    print(f"{col:30} {score:6.3f} {ks.statistic:6.3f} {ks.pvalue:9.2g}"
          f"{'  DERIVE' if alerte else ''}")
print("Variables en derive :", derives or "aucune")
sys.exit(2 if derives else 0)
