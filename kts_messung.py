"""Die vorgerechneten Messreihen: welche Einstellungen, was je Prüfpunkt festgehalten wird. Rechnet nur, schreibt nichts (siehe tools/erzeuge_daten.py).

Alle Größen werden auf den in float32 gerundeten Gewichten gemessen: genau diese Gewichte liegen in kts_gewichte.json, die App fährt also mit denselben
Zahlen, aus denen die Messreihen stammen. Läuft eine Einstellung davon (alle Läufe mit einem Gewicht über 10⁹ im Betrag, oder eines über 10³⁰), wird nicht
weitergelernt: Die späteren Prüfpunkte wiederholen die Zahlen des letzten gerechneten, „abgebrochen_bei“ nennt ihn."""

import numpy as np

import kts_auswerten as aus
import kts_lernen as lern

SCHRITTE = 100_000
LAEUFE = 20
PRUEFPUNKTE = tuple(range(5_000, SCHRITTE + 1, 5_000))
STAENDE = (5_000, 10_000, 20_000, 40_000, 70_000, 100_000)      # Trainingsstände mit gespeicherten Gewichten
TAU = 20_000                                                    # fallender Schritt: α/(1 + t/TAU), fallende Erkundung entsprechend
EPS_FAHREN = 0.05
DAVON = 1e9

GRUND = lern.Einstellung()


def _e(**aenderung) -> lern.Einstellung:
    return lern.Einstellung(**aenderung)


EINSTELLUNGEN = {
    "basis": GRUND,
    "eps0": _e(eps=0.0),
    "q": _e(verfahren="q"),
    "a_faellt": _e(tau_alpha=TAU),
    "ae_faellt": _e(tau_alpha=TAU, tau_eps=TAU),
    "a01": _e(alpha=0.1),
    "a02": _e(alpha=0.2),
    "a10": _e(alpha=1.0),
    "a15": _e(alpha=1.5),
    "q0_100": _e(q0=-100.0),
    "kacheln1": _e(kacheln=1),
    "kacheln16": _e(kacheln=16),
}
# dieselben Einstellungen mit anderen Zufalls-Seeds des Lernens (Streuung der Zählungen)
WIEDERHOLUNGEN = ("basis", "eps0", "q", "a_faellt", "ae_faellt")
for _name in WIEDERHOLUNGEN:
    for _seed in (2, 3):
        _k = EINSTELLUNGEN[_name]
        EINSTELLUNGEN[f"{_name}_s{_seed}"] = lern.Einstellung(**{**_k.__dict__, "seed": _seed})

GESPEICHERT = ("basis", "eps0")                                 # hier werden die Gewichte mitgespeichert
EPS_FAHR_MESSEN = ("basis", "eps0", "basis_s2", "basis_s3", "eps0_s2", "eps0_s3", "q", "q_s2", "q_s3")


def runde(x, stellen: int = 6):
    return None if x is None or not np.isfinite(x) else round(float(x), stellen)


def messe(name: str, massstab: float, laeufe: int = LAEUFE, pruefpunkte=PRUEFPUNKTE, mit_gewichten: bool | None = None):
    """Trainiert eine Einstellung und wertet jeden Prüfpunkt aus. Rückgabe (Kennzahlen-dict, Gewichte {t: float32-Array} oder {})."""
    e = EINSTELLUNGEN[name]
    speichern = name in GESPEICHERT if mit_gewichten is None else mit_gewichten
    fahr_eps = name in EPS_FAHR_MESSEN
    probe = aus.probepunkte()
    vorher = None
    zeilen = {k: [] for k in ("an", "mittel", "gut", "wechsel", "lern_median", "lern_fahrten", "max_w")}
    ende = {}
    gewichte = {}
    haenger = {}
    abgebrochen = None
    for t, W, laengen in lern.lerne(e, max(pruefpunkte), pruefpunkte, laeufe=laeufe):
        groesste = np.abs(W).reshape(laeufe, -1).max(axis=1)
        W32 = W.astype(np.float32) if groesste.max() < 1e30 else None
        Wm = W if W32 is None else W32.astype(np.float64)
        erg = aus.fahre(Wm, e.kacheln, e.lagen)
        k = aus.kennzahlen(erg["angekommen"], erg["schritte"], massstab)
        aktion = aus.gierige_aktion(Wm, e.kacheln, e.lagen, probe)
        zeilen["an"].append([int(x) for x in k["angekommen"]])
        zeilen["mittel"].append([runde(x) for x in k["mittel"]])
        zeilen["gut"].append([int(x) for x in k["gut"]])
        zeilen["wechsel"].append(None if vorher is None else [runde(x) for x in aus.politikwechsel(vorher, aktion)])
        zeilen["lern_median"].append([runde(float(np.median(x))) if x else None for x in laengen])
        zeilen["lern_fahrten"].append([len(x) for x in laengen])
        zeilen["max_w"].append([runde(float(x), 3) for x in groesste])
        vorher = aktion
        if speichern and t in STAENDE:
            gewichte[t] = W32
        if fahr_eps and (t in STAENDE):
            f = aus.fahre(Wm, e.kacheln, e.lagen, eps=EPS_FAHREN)
            kf = aus.kennzahlen(f["angekommen"], f["schritte"], massstab)
            ende[str(t)] = {"an": [int(x) for x in kf["angekommen"]], "mittel": [runde(x) for x in kf["mittel"]], "gut": [int(x) for x in kf["gut"]]}
        if t == max(pruefpunkte) and fahr_eps:
            s = aus.fahre(Wm, e.kacheln, e.lagen, spur=True)
            haenger = {"faelle": [[i, runde(a, 3), runde(b, 4), runde(float(s["orte"][-1, i, 0]), 3), runde(float(s["orte"][-1, i, 1]), 3)]
                                  for i, a, b in aus.haengende_starts(s)]}
        if (groesste > DAVON).all() or groesste.max() > 1e30:
            abgebrochen = t
            break
    for _ in range(len(pruefpunkte) - len(zeilen["an"])):          # nach dem Davonlaufen: letzte Zahlen wiederholen
        for feld in ("an", "mittel", "gut", "max_w"):
            zeilen[feld].append(zeilen[feld][-1])
        zeilen["wechsel"].append(None)
        zeilen["lern_median"].append([None] * laeufe)
        zeilen["lern_fahrten"].append([0] * laeufe)
    zeilen["abgebrochen_bei"] = abgebrochen
    zeilen["pruefpunkte"] = list(pruefpunkte)
    zeilen["mit_eps_fahren"] = ende
    zeilen["haenger"] = haenger
    return zeilen, gewichte
