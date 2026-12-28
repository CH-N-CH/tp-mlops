"""Interroge /health toutes les 10 secondes et signale les pannes."""
import time
import urllib.request
from datetime import datetime

URL = "http://127.0.0.1:8000/health"

echecs = 0
while True:
    heure = datetime.now().strftime("%H:%M:%S")
    try:
        urllib.request.urlopen(URL, timeout=3)
        if echecs:
            print(f"{heure} RETABLI apres {echecs} echec(s)", flush=True)
        else:
            print(f"{heure} OK", flush=True)
        echecs = 0
    except OSError:
        echecs += 1
        print(f"{heure} ALERTE : service indisponible (echec {echecs})", flush=True)
    time.sleep(10)
