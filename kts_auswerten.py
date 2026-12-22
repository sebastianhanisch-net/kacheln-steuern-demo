"""Die mitgenommene Politik prüfen: gierig fahren (oder mit kleinem ε), von immer denselben Starts aus, ohne weiterzulernen.

Alle Läufe fahren von denselben 100 Starts mit denselben Rauschwürfen (gepaarter Vergleich). Nur numpy, Grundrechenarten und Vergleiche."""

import numpy as np

import kts_lernen as lern
import kts_rng as fa_rng
import kts_welt as welt

SEED_FAHRT = 1000                # Zufalls-Seed der Auswertung (Starts und Rauschen), getrennt vom Lernen
STARTS = 100
GRENZE = 400                     # Schritte, nach denen eine Fahrt als „nicht angekommen“ gilt
STROM_FAHR_EPS = 45
STROM_FAHR_AKTION = 46
GUT_FAKTOR = 1.2                 # „gut“: alle Starts kommen an, im Mittel höchstens das 1,2-Fache des Maßstabs
PROBE_N = 30                     # Probegitter 30 × 30 für den Politikwechsel


def startpunkte(starts: int = STARTS) -> np.ndarray:
    return welt.flaeche_start(SEED_FAHRT, 0, np.arange(starts))


def fahre(W: np.ndarray, kacheln: int, lagen: int, eps: float = 0.0, laeufe_nr=None, starts: int = STARTS, grenze: int = GRENZE, spur: bool = False) -> dict:
    """Fahrt jeder Zeile von W (m, merkmale, 4) von allen Starts. Gleichstand: kleinste Aktionsnummer.

    Rückgabe: angekommen (m, starts), schritte (m, starts) und bei spur=True die Orte (schritte+1, m·starts, 2) sowie je Schritt, ob der Zug ins
    Regal führte und abgewiesen wurde (schritte, m·starts)."""
    m, f = W.shape[0], W.shape[1]
    laeufe_nr = np.arange(m) if laeufe_nr is None else np.asarray(laeufe_nr)
    pos = np.tile(startpunkte(starts), (m, 1))
    zeile = np.repeat(np.arange(m), starts)
    nr = np.tile(np.arange(starts), m)
    flachW = W.reshape(m * f, 4)
    schritte = np.full(m * starts, grenze)
    aktiv = np.arange(m * starts)
    orte, abgewiesen = [pos.copy()], []
    for t in range(grenze):
        if len(aktiv) == 0:
            break
        p = pos[aktiv]
        gi = (zeile[aktiv] * f)[:, None] + lern.kachel_index(p, kacheln, lagen)
        a = lern.summe(flachW.take(gi, axis=0), 1).argmax(axis=1)
        if eps > 0:
            c = nr[aktiv] * grenze + t
            u = fa_rng.uniform(SEED_FAHRT, STROM_FAHR_EPS, laeufe_nr[zeile[aktiv]], c)
            z = fa_rng.ganzzahl(SEED_FAHRT, STROM_FAHR_AKTION, laeufe_nr[zeile[aktiv]], c, 4)
            a = np.where(u < eps, z, a)
        neu, fertig, regal = welt.bewege(p, a, welt.rauschen(SEED_FAHRT, nr[aktiv], t))
        pos[aktiv] = neu
        if spur:
            orte.append(pos.copy())
            r = np.zeros(m * starts, bool)
            r[aktiv] = regal
            abgewiesen.append(r)
        schritte[aktiv[fertig]] = t + 1
        aktiv = aktiv[~fertig]
    an = np.ones(m * starts, bool)
    an[aktiv] = False
    erg = {"angekommen": an.reshape(m, starts), "schritte": schritte.reshape(m, starts)}
    if spur:
        erg["orte"] = np.stack(orte)
        erg["abgewiesen"] = np.stack(abgewiesen) if abgewiesen else np.zeros((0, m * starts), bool)
    return erg


def kennzahlen(angekommen: np.ndarray, schritte: np.ndarray, massstab: float) -> dict:
    """Je Lauf: Zahl der angekommenen Starts, mittlere Schritte dieser Fahrten (nan ohne Ankunft), gut (alle angekommen und Mittel ≤ 1,2 × Maßstab)."""
    n_an = angekommen.sum(axis=1)
    summe = np.where(angekommen, schritte, 0).sum(axis=1)
    mittel = np.where(n_an > 0, summe / np.maximum(n_an, 1), np.nan)
    gut = (n_an == angekommen.shape[1]) & (summe <= GUT_FAKTOR * massstab * angekommen.shape[1])
    return {"angekommen": n_an.astype(int), "mittel": mittel, "gut": gut}


def haengende_starts(erg: dict, fenster: int = 100) -> list:
    """Für jede nicht angekommene Fahrt: (Nummer in der gestapelten Reihe, Anteil der letzten `fenster` Schritte, die am Regal abgewiesen wurden,
    größte Ausdehnung des Orts in diesen Schritten). Braucht spur=True."""
    an = erg["angekommen"].reshape(-1)
    orte, abg = erg["orte"], erg["abgewiesen"]
    raus = []
    for i in np.flatnonzero(~an):
        stueck = orte[-fenster:, i]
        breite = float((stueck.max(axis=0) - stueck.min(axis=0)).max())
        raus.append((int(i), float(abg[-fenster:, i].mean()), breite))
    return raus


def probepunkte(n: int = PROBE_N) -> np.ndarray:
    """Mittelpunkte eines n×n-Gitters ohne Regal und Ziel."""
    g = (np.arange(n) + 0.5) / n
    p = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    return p[~(welt.im_regal(p) | welt.im_ziel(p))]


def q_am_ort(W: np.ndarray, kacheln: int, lagen: int, punkte: np.ndarray) -> np.ndarray:
    """q-Werte aller Läufe an den Punkten: (m, punkte, 4)."""
    idx = lern.kachel_index(punkte, kacheln, lagen)
    return lern.summe(W[:, idx], 2)     # W[:, idx]: (m, punkte, lagen, 4)


def gierige_aktion(W: np.ndarray, kacheln: int, lagen: int, punkte: np.ndarray) -> np.ndarray:
    return q_am_ort(W, kacheln, lagen, punkte).argmax(axis=2)


def politikwechsel(vorher: np.ndarray, nachher: np.ndarray) -> np.ndarray:
    """Anteil der Probepunkte mit anderer gieriger Aktion, je Lauf."""
    return (vorher != nachher).mean(axis=1)
