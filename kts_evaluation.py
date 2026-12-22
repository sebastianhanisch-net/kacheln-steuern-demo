"""Kennzahlen aus den Messreihen und die Verdikte (reine Funktionen: Zahlen rein, (Art, Text) raus)."""

import numpy as np

import kts_auswerten as aus
import kts_constants as C
import kts_daten as D

STARTS = aus.STARTS
LAEUFE = C.LAEUFE
SPAET_AB = 0.75          # „letztes Viertel“: Prüfpunkte nach 75 % der Übergänge
HALB_AB = 0.5
AB_UEBERGANG = 20_000    # ab hier vergleichen wir gute und nicht gute Prüfpunkte (vorher sind fast alle nicht gut)
AM_REGAL = 0.9           # „am Regal“: mindestens dieser Anteil der letzten 100 Züge wurde abgewiesen


def komma(x, stellen: int = 1) -> str:
    """Zahl mit Dezimalkomma; Tausender mit schmalem Leerzeichen."""
    s = f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")
    return s


def ganz(x) -> str:
    return komma(x, 0)


def prozent(anteil, stellen: int = 0) -> str:
    return komma(100.0 * anteil, stellen) + " %"


def reihe(name: str) -> dict:
    return D.daten()["reihen"][name]


def massstab() -> float:
    return D.daten()["massstab"]["massstab"]


def je_gut_und_verloren(gut: np.ndarray) -> tuple:
    """gut: (Prüfpunkte, Läufe). Zahl der Läufe, die mindestens einmal gut waren, und davon die, die danach noch einmal nicht gut waren."""
    je, verloren = 0, 0
    for lauf in range(gut.shape[1]):
        stellen = np.flatnonzero(gut[:, lauf])
        if len(stellen) == 0:
            continue
        je += 1
        if not gut[stellen[0]:, lauf].all():
            verloren += 1
    return je, verloren


def mittel_mit_nichtankunft(zeilen: dict) -> np.ndarray:
    """(Prüfpunkte, Läufe): mittlere Fahrtlänge über alle 100 Starts; ein nicht angekommener Start zählt mit der Grenze von 400 Schritten."""
    an = np.array(zeilen["an"], dtype=float)
    mittel = np.array([[0.0 if m is None else m for m in z] for z in zeilen["mittel"]])
    return (an * mittel + (STARTS - an) * aus.GRENZE) / STARTS


def pruefpunkt_vergleich(zeilen: dict, mass: float) -> dict:
    """Ab 20 000 Übergängen über alle Lauf-Prüfpunkte: wie viele sind nicht gut, wie viele davon allein wegen nicht angekommener Starts (die angekommenen
    sind schnell genug), wie viele Starts dann fehlen (Median und Höchstwert) und wie lang die Fahrten BEIM LERNEN an nicht guten und an guten Prüfpunkten waren."""
    ab = np.array(zeilen["pruefpunkte"]) >= AB_UEBERGANG
    gut = np.array(zeilen["gut"], dtype=bool)[ab]
    an = np.array(zeilen["an"])[ab]
    mittel = np.array([[np.inf if m is None else m for m in z] for z in zeilen["mittel"]])[ab]
    lern = np.array([[np.nan if x is None else x for x in z] for z in zeilen["lern_median"]], dtype=float)[ab]
    nur = ~gut & (an < STARTS) & (mittel <= aus.GUT_FAKTOR * mass)
    fehlt = STARTS - an[nur]
    return {
        "nicht_gut": int((~gut).sum()),
        "nur_haenger": int(nur.sum()),
        "fehlt_median": float(np.median(fehlt)) if len(fehlt) else 0.0,
        "fehlt_max": int(fehlt.max()) if len(fehlt) else 0,
        "lern_nicht_gut": float(np.nanmedian(lern[~gut])) if (~gut).any() else float("nan"),
        "lern_gut": float(np.nanmedian(lern[gut])) if gut.any() else float("nan"),
    }


def kennzahlen(zeilen: dict) -> dict:
    pp = np.array(zeilen["pruefpunkte"])
    ende = pp[-1]
    gut = np.array(zeilen["gut"], dtype=bool)
    an = np.array(zeilen["an"])
    spaet, halb = pp > SPAET_AB * ende, pp > HALB_AB * ende
    je, verloren = je_gut_und_verloren(gut)
    wechsel = np.array([w for p, w in zip(pp, zeilen["wechsel"]) if p > SPAET_AB * ende and w is not None])
    mittel = np.array([m for m in zeilen["mittel"][-1] if m is not None])
    lern = np.array([x for x in zeilen["lern_median"][-1] if x is not None])
    return {
        "ende_gut": int(gut[-1].sum()),
        "je_gut": je,
        "verloren": verloren,
        "gut_zweite_haelfte": float(gut[halb].mean()),
        "schlecht_spaet": float(1.0 - gut[spaet].mean()),
        "zu_lang_spaet": float((mittel_mit_nichtankunft(zeilen)[spaet] > aus.GUT_FAKTOR * massstab()).mean()),
        "wechsel_spaet": float(wechsel.mean()) if len(wechsel) else float("nan"),
        "angekommen_ende": int(an[-1].sum()),
        "nicht_ende": int(an.shape[1] * STARTS - an[-1].sum()),
        "laeufe_vollstaendig": int((an[-1] == STARTS).sum()),
        "mittel_ende": float(mittel.mean()) if len(mittel) else float("nan"),
        "lern_median_ende": float(np.median(lern)) if len(lern) else float("nan"),
        "max_w": float(max(zeilen["max_w"][-1])),
        "davon": zeilen.get("abgebrochen_bei"),
    }


def summen(name: str) -> dict:
    """Zählungen über die drei Zufalls-Seeds (je 20 Läufe): Summen der Läufe, Mittel der Anteile."""
    ks = [kennzahlen(reihe(name + s)) for s in C.SEEDS_WIEDERHOLT]
    return {
        "laeufe": LAEUFE * len(ks),
        "ende_gut": [k["ende_gut"] for k in ks],
        "je_gut": [k["je_gut"] for k in ks],
        "verloren": [k["verloren"] for k in ks],
        "nicht_ende": [k["nicht_ende"] for k in ks],
        "wechsel_spaet": [k["wechsel_spaet"] for k in ks],
        "schlecht_spaet": [k["schlecht_spaet"] for k in ks],
        "zu_lang_spaet": [k["zu_lang_spaet"] for k in ks],
    }


def stand_zahlen(name: str, stand: int, eps_an: bool) -> dict:
    """Alle 20 Läufe am Trainingsstand: angekommene Starts je Lauf, mittlere Schritte, gut."""
    zeilen = reihe(name)
    if eps_an:
        quelle = zeilen["mit_eps_fahren"][str(stand)]
        an, gut = quelle["an"], quelle["gut"]
    else:
        i = zeilen["pruefpunkte"].index(stand)
        an, gut = zeilen["an"][i], zeilen["gut"][i]
    return {"an": an, "nicht": int(LAEUFE * STARTS - sum(an)), "vollstaendig": sum(1 for x in an if x == STARTS), "gut": sum(gut)}


def haengefaelle(name: str) -> dict:
    """Die nicht angekommenen Fahrten am letzten Prüfpunkt (gierig) und was in ihren letzten 100 Schritten passierte."""
    faelle = reihe(name)["haenger"].get("faelle", [])
    am_regal = [f for f in faelle if f[1] >= AM_REGAL]
    return {
        "faelle": len(faelle),
        "am_regal": len(am_regal),
        "am_ort": sum(1 for f in faelle if f[2] <= 0.0),
    }


def haenger_fahrt(erg: dict) -> dict:
    """Dasselbe für genau die Fahrt, die die Fahrspuren zeigen (gewählter Lauf, Stand und Fahrmodus): wie viele ✕, und wie viele davon am Regal."""
    faelle = aus.haengende_starts(erg)
    return {"faelle": len(faelle), "am_regal": sum(1 for _, anteil, _ in faelle if anteil >= AM_REGAL)}


def text_haenger(ende: dict, sicht: dict, lernen_name: str) -> str:
    """ende: haengefaelle() (Trainingsende, gierig, alle Läufe). sicht: haenger_fahrt() der gezeigten Fahrt."""
    if ende["faelle"]:
        text = (f"**Warum hängt eine Fahrt?** Am Ende des Trainings ({lernen_name}, gierig) kommen in allen {LAEUFE} Läufen zusammen {ganz(ende['faelle'])} Starts nicht an. "
                f"Bei {ganz(ende['am_regal'])} davon wurden in den letzten 100 Schritten mindestens 90 % der Züge **am Regal abgewiesen**: Die gierige Richtung zeigt ins Regal, "
                f"der Roboter bleibt stehen, sieht denselben Ort und wählt dieselbe Richtung wieder. Bei {ganz(ende['am_ort'])} davon hat er sich in diesen 100 Schritten gar nicht bewegt.")
    else:
        text = f"Am Ende des Trainings ({lernen_name}, gierig) kommen in dieser Einstellung alle Starts an; es gibt dort keine hängende Fahrt zu untersuchen."
    if not sicht["faelle"]:
        return text + " In den Fahrspuren oben (gewählter Lauf, Trainingsstand und Fahrmodus) kommen alle Starts an."
    text += (f" In den Fahrspuren oben (gewählter Lauf, Trainingsstand und Fahrmodus) stehen {ganz(sicht['faelle'])} ✕; "
             f"bei {ganz(sicht['am_regal'])} davon wurden mindestens 90 % der letzten 100 Züge am Regal abgewiesen")
    if sicht["am_regal"] == sicht["faelle"]:
        return text + ", diese ✕ liegen also am Rand des Regals."
    return text + ", die übrigen nicht: Sie können auch anderswo liegen."


def delta_schritte(n_an: int, mittel: float, mass: float) -> tuple:
    """(Text, delta_color) unter „Schritte im Mittel“. Verglichen wird nur, wenn alle Starts ankommen: sonst wären es nicht dieselben Starts wie beim Maßstab."""
    if n_an == STARTS:
        return f"{mittel - mass:+.1f}".replace(".", ",") + " gegen Maßstab", "inverse"
    if n_an == 0:
        return "kein Start kommt an", "off"
    return f"kein Vergleich: {STARTS - n_an} Starts ohne Ankunft", "off"


# ---------------------------------------------------------------- Verdikte


def verdict_fahrt(n_an: int, mittel: float, mass: float, gesamt: dict, eps_an: bool):
    art_fahrt = "mit Erkundung beim Fahren (ε = 0,05)" if eps_an else "gierig (ohne Erkundung)"
    rest = (f" Über alle {LAEUFE} Läufe an diesem Trainingsstand: {ganz(gesamt['nicht'])} von {ganz(LAEUFE * STARTS)} Starts kommen nicht an, "
            f"in {gesamt['vollstaendig']} von {LAEUFE} Läufen kommen alle an.")
    if n_an < STARTS:
        haengen = STARTS - n_an
        kopf = f"Dieser Lauf fährt {art_fahrt}: {haengen} von {STARTS} Starts kommen nicht an (Grenze {aus.GRENZE} Schritte)."
        return "warning", kopf + rest
    if mittel > aus.GUT_FAKTOR * mass:
        kopf = (f"Dieser Lauf fährt {art_fahrt}: alle {STARTS} Starts kommen an, brauchen aber im Mittel {komma(mittel)} Schritte, "
                f"mehr als das 1,2-Fache des Maßstabs ({komma(mass)}).")
        return "info", kopf + rest
    kopf = f"Dieser Lauf fährt {art_fahrt}: alle {STARTS} Starts kommen an, im Mittel nach {komma(mittel)} Schritten (Maßstab {komma(mass)})."
    return "success", kopf + rest


def verdict_bleiben(kz: dict, punkte: int = 20):
    if kz.get("davon"):
        return "warning", (f"Die Gewichte laufen davon: Nach {ganz(kz['davon'])} Übergängen liegt in jedem Lauf ein Gewicht über 10⁹ (hier wird nicht weitergelernt). "
                           f"Einmal gut waren {kz['je_gut']} von {LAEUFE} Läufen, am letzten gerechneten Prüfpunkt {kz['ende_gut']}.")
    if kz["je_gut"] == 0:
        return "warning", f"Kein Lauf hatte an einem der {punkte} Prüfpunkte eine gute Politik; am Ende kommen {ganz(kz['angekommen_ende'])} von {ganz(LAEUFE * STARTS)} Starts an."
    text = (f"{kz['je_gut']} von {LAEUFE} Läufen hatten an mindestens einem Prüfpunkt eine gute Politik, "
            f"{kz['verloren']} davon waren an einem späteren Prüfpunkt wieder nicht gut; am Ende gut: {kz['ende_gut']} von {LAEUFE}.")
    return ("warning" if kz["verloren"] else "success"), text


def verdict_beruhigung(plan: str, kz: dict, fest: dict):
    w, s = kz["wechsel_spaet"], kz["schlecht_spaet"]
    lage = (f"Im letzten Viertel ändert sich die gierige Aktion von Prüfpunkt zu Prüfpunkt an {prozent(w, 1)} der Probepunkte, "
            f"{prozent(s, 1)} der Lauf-Prüfpunkte sind nicht gut.")
    if plan == "fest":
        return "info", lage
    wf, sf = fest["wechsel_spaet"], fest["schlecht_spaet"]
    vergleich = f" Mit festem α und ε: {prozent(wf, 1)} und {prozent(sf, 1)}."
    if w < wf and s < sf:
        return "success", lage + vergleich + f" „{C.PLAN_NAMEN[plan]}“ ändert die Politik seltener und hat weniger schlechte Prüfpunkte."
    if w < wf and s > sf:
        return "warning", lage + vergleich + f" „{C.PLAN_NAMEN[plan]}“ ändert die Politik seltener, hat aber mehr schlechte Prüfpunkte."
    if w < wf:
        return "info", lage + vergleich + f" „{C.PLAN_NAMEN[plan]}“ ändert die Politik seltener, die schlechten Prüfpunkte nehmen aber nicht ab."
    return "warning", lage + vergleich + f" „{C.PLAN_NAMEN[plan]}“ beruhigt die Politik hier nicht."


def verdict_verfahren(sarsa: dict, q: dict):
    """sarsa, q: Ergebnis von summen()."""
    es, eq = sum(sarsa["ende_gut"]), sum(q["ende_gut"])
    n = sarsa["laeufe"]
    text = (f"Am Ende gut: SARSA {es} von {n} Läufen, Q-Learning {eq} von {n} Läufen (je 3 Zufalls-Seeds zu {LAEUFE} Läufen). "
            f"Später wieder verloren: SARSA {sum(sarsa['verloren'])} von {sum(sarsa['je_gut'])}, Q-Learning {sum(q['verloren'])} von {sum(q['je_gut'])} Läufen, die einmal gut waren.")
    for feld, was in (("wechsel_spaet", "wechselt die Politik seltener"), ("schlecht_spaet", "sind weniger Prüfpunkte nicht gut")):
        if max(q[feld]) < min(sarsa[feld]):
            text += (f" Im letzten Viertel {was} bei Q-Learning, bei jedem der drei Seeds (Q-Learning {prozent(min(q[feld]))} bis {prozent(max(q[feld]))}, "
                     f"SARSA {prozent(min(sarsa[feld]))} bis {prozent(max(sarsa[feld]))}).")
    s_min, s_max, q_min, q_max = min(sarsa["ende_gut"]), max(sarsa["ende_gut"]), min(q["ende_gut"]), max(q["ende_gut"])
    if s_min > q_max:
        return "info", text + " Bei jedem der drei Seeds hat SARSA hier mehr gute Läufe am Ende."
    if q_min > s_max:
        return "info", text + " Bei jedem der drei Seeds hat Q-Learning hier mehr gute Läufe am Ende."
    return "info", text + f" Bei den guten Läufen am Ende überlappen die Bereiche je Seed (SARSA {s_min} bis {s_max}, Q-Learning {q_min} bis {q_max}): darin ist kein Unterschied belegt."
