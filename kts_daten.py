"""Die vorgerechneten Dateien lesen und schreiben: kts_daten.json (Kennzahlen), kts_gewichte.json (Gewichte je Trainingsstand, float32, zlib, base64)."""

import base64
import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np

ORDNER = Path(__file__).resolve().parent
DATEI_DATEN = ORDNER / "kts_daten.json"
DATEI_GEWICHTE = ORDNER / "kts_gewichte.json"


def packe(W: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(W, dtype="<f4").tobytes(), 9)).decode("ascii")


def entpacke(text: str, form) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype="<f4").reshape(form)


@lru_cache(maxsize=1)
def daten() -> dict:
    return json.loads(DATEI_DATEN.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _gewichte_roh() -> dict:
    return json.loads(DATEI_GEWICHTE.read_text(encoding="utf-8"))


def gewichte(name: str, stand: int) -> np.ndarray:
    """(Läufe, Merkmale, 4) als float64 (aus den gespeicherten float32-Werten)."""
    roh = _gewichte_roh()
    block = roh["bloecke"][name][str(stand)]
    return entpacke(block, roh["form"]).astype(np.float64)
