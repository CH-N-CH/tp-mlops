"""Porte de qualite : refuse un modele trop faible ou moins bon que le champion."""
import json
import sys
from pathlib import Path

cv = json.loads(Path("metriques.json").read_text())["cv_mean"]
champion = json.loads(Path("metriques_champion.json").read_text())["cv_mean"]
minimum = max(0.90, champion - 0.005)

print(f"cv_mean = {cv:.3f}, minimum exige = {minimum:.3f}")
if cv < minimum:
    print("REFUSE")
    sys.exit(1)
print("ACCEPTE")
