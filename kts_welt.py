"""Die stetige Lagerfläche: Zustand (x, y) im Einheitsquadrat, vier Fahrtrichtungen, Rauschen, ein Regal in der Mitte, Ziel oben rechts.

Auszug aus dem gemeinsamen Messkern der Linie (nur der Teil zur stetigen Lagerfläche). Nur numpy, Zufall ausschließlich aus `kts_rng` (SplitMix64).
`flaeche_schritt` und `merkmale_flaeche` sind die einfache Fassung; die schnelle Lernschleife in `kts_lernen` wird in den Tests gegen sie geprüft."""

import numpy as np

import kts_rng as fa_rng

# Ströme dieser Demo (über 30, getrennt von den Strömen in kts_rng)
STROM_FLAECHE_RAUSCHEN_X = 31
STROM_FLAECHE_RAUSCHEN_Y = 32
STROM_FLAECHE_START = 33
STROM_ERKUNDEN = 34
STROM_AKTION = 35
STROM_GLEICHSTAND = 36

FLAECHE_SCHRITT = 0.05
FLAECHE_RAUSCHEN = 0.01
FLAECHE_REGAL = (0.35, 0.65, 0.25, 0.75)  # x_von, x_bis, y_von, y_bis
FLAECHE_ZIEL = 0.9                        # Ziel: x >= ZIEL und y >= ZIEL
START_SEITE = 0.2                         # Start gleichverteilt in [0, START_SEITE)^2
RICHTUNGEN = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])  # hoch, rechts, runter, links
AKTIONEN = ("hoch", "rechts", "runter", "links")


def im_regal(pos) -> np.ndarray:
    x0, x1, y0, y1 = FLAECHE_REGAL
    x, y = pos[..., 0], pos[..., 1]
    return (x > x0) & (x < x1) & (y > y0) & (y < y1)


def im_ziel(pos) -> np.ndarray:
    return (pos[..., 0] >= FLAECHE_ZIEL) & (pos[..., 1] >= FLAECHE_ZIEL)


def flaeche_schritt(seed: int, lauf, zaehler, pos, aktion):
    """pos (m, 2), aktion (m,). Belohnung −1 je Schritt, gamma = 1; Ziel beendet. Wand: an den Rand geklemmt;
    Zug ins Regal: der Roboter bleibt stehen. Rückgabe (pos_neu, belohnung, fertig)."""
    pos = np.asarray(pos, dtype=float)
    rx = fa_rng.uniform(seed, STROM_FLAECHE_RAUSCHEN_X, lauf, zaehler) * 2.0 - 1.0
    ry = fa_rng.uniform(seed, STROM_FLAECHE_RAUSCHEN_Y, lauf, zaehler) * 2.0 - 1.0
    rausch = np.stack(np.broadcast_arrays(rx, ry), axis=-1) * FLAECHE_RAUSCHEN
    neu = np.clip(pos + FLAECHE_SCHRITT * RICHTUNGEN[aktion] + rausch, 0.0, 1.0)
    neu = np.where(im_regal(neu)[..., None], pos, neu)
    fertig = im_ziel(neu)
    return neu, np.full(fertig.shape, -1.0), fertig


def rauschen(seed: int, lauf, zaehler) -> np.ndarray:
    """Der Rauschvektor eines Schritts (wie in `flaeche_schritt`), in Blöcken vorziehbar."""
    rx = fa_rng.uniform(seed, STROM_FLAECHE_RAUSCHEN_X, lauf, zaehler) * 2.0 - 1.0
    ry = fa_rng.uniform(seed, STROM_FLAECHE_RAUSCHEN_Y, lauf, zaehler) * 2.0 - 1.0
    return np.stack(np.broadcast_arrays(rx, ry), axis=-1) * FLAECHE_RAUSCHEN


def bewege(pos, aktion, rausch):
    """Wie `flaeche_schritt` mit vorgezogenem Rauschen. Rückgabe (pos_neu, fertig, ins_regal)."""
    neu = np.minimum(np.maximum(pos + FLAECHE_SCHRITT * RICHTUNGEN[aktion] + rausch, 0.0), 1.0)
    regal = im_regal(neu)
    neu = np.where(regal[..., None], pos, neu)
    return neu, im_ziel(neu), regal


def flaeche_start(seed: int, lauf, episode) -> np.ndarray:
    """Start gleichverteilt im Quadrat [0, 0,2)²."""
    x = fa_rng.uniform(seed, STROM_FLAECHE_START, lauf, 2 * np.asarray(episode))
    y = fa_rng.uniform(seed, STROM_FLAECHE_START, lauf, 2 * np.asarray(episode) + 1)
    return np.stack(np.broadcast_arrays(x, y), axis=-1) * START_SEITE


def merkmale_flaeche(pos, kacheln: int, lagen: int) -> np.ndarray:
    """Kachelkodierung in 2D, Lage k um (k/lagen, 3k/lagen mod 1) Kachelbreiten verschoben. Form (m, lagen·(kacheln+1)²)."""
    pos = np.atleast_2d(pos)
    m, breite = len(pos), kacheln + 1
    phi = np.zeros((m, lagen * breite * breite))
    for k in range(lagen):
        ix = np.clip((pos[:, 0] * kacheln + k / lagen).astype(int), 0, kacheln)
        iy = np.clip((pos[:, 1] * kacheln + (3 * k % lagen) / lagen).astype(int), 0, kacheln)
        phi[np.arange(m), k * breite * breite + ix * breite + iy] = 1.0
    return phi
