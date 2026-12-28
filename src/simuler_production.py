"""Cree un lot de production normal et un lot derive (120 vins chacun)."""
import numpy as np
import pandas as pd

ref = pd.read_csv("data/vins.csv")
rng = np.random.default_rng(42)

normal = ref.sample(120, replace=True, random_state=1)
derive = ref.sample(120, replace=True, random_state=2)
derive["alcohol"] += 1.2
derive["color_intensity"] *= 1.5
derive["proline"] += rng.normal(0, 30, len(derive))

normal.to_csv("data/production_normale.csv", index=False)
derive.to_csv("data/production_derive.csv", index=False)
print("Deux lots crees dans data/")
