"""Jede Zahl der README wird hier aus Code oder Messreihen berechnet und im Wortlaut der README gesucht.

Ausnahmen (Messung dieser README, nicht im Test): die Laufzeitangabe „rund 25 Minuten“ (hängt vom Rechner ab), die Zahlen 3 (α = 1,0),
13 bis 26 aus der früheren Planungsmessung unter „Befunde und Korrekturen“ (früherer, fremder Code) und die Zeile „nur ε fällt“ unter „Was beruhigt?“
(drei weitere Trainings, die nicht zu den vorgerechneten Reihen gehören)."""

import re
from pathlib import Path

import numpy as np

import kts_auswerten as aus
import kts_constants as C
import kts_evaluation as ev
import kts_lernen as lern
import kts_messung as M
import kts_orakel as orakel
import kts_welt as welt

README = re.sub(r"\s+", " ", (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8"))
SEEDS = C.SEEDS_WIEDERHOLT


def steht(text: str):
    assert re.sub(r"\s+", " ", text) in README, text


def kz(name: str) -> dict:
    return ev.kennzahlen(ev.reihe(name))


def drei(name: str, feld: str) -> list:
    return [kz(name + s)[feld] for s in SEEDS]


def pz(anteile, stellen: int) -> str:
    return " / ".join(ev.komma(100 * x, stellen) for x in anteile) + " %"


def test_modell_und_methodik():
    assert (welt.FLAECHE_SCHRITT, welt.FLAECHE_RAUSCHEN, welt.FLAECHE_ZIEL, welt.START_SEITE) == (0.05, 0.01, 0.9, 0.2)
    assert welt.FLAECHE_REGAL == (0.35, 0.65, 0.25, 0.75)
    steht("Schritt 0,05, Rauschen ±0,01")
    steht("$(0{,}35 < x < 0{,}65,\\ 0{,}25 < y < 0{,}75)$")
    e = lern.Einstellung()
    assert (e.alpha, e.eps, e.q0, e.kacheln, e.lagen, e.cap) == (0.5, 0.1, 0, 8, 8, 1000)
    assert M.EINSTELLUNGEN["basis"] == e
    steht("8 gegeneinander verschobene Raster zu je 8 × 8 Kacheln")
    steht("Fahrten werden nach 1 000 Schritten abgebrochen")
    assert (aus.STARTS, aus.GRENZE, aus.GUT_FAKTOR, C.LAEUFE, M.SCHRITTE, aus.SEED_FAHRT) == (100, 400, 1.2, 20, 100_000, 1000)
    steht("100 feste Starts")
    steht("Abbruch nach 400 Schritten")
    steht("alle 5 000 Übergänge (20 Prüfpunkte bis 100 000)")
    assert list(M.PRUEFPUNKTE) == list(range(5_000, 100_001, 5_000))
    assert len(M.EINSTELLUNGEN) == 22 and len(M.STAENDE) == 6 and M.GESPEICHERT == ("basis", "eps0")
    steht("22 Einstellungen")
    steht("an 6 Trainingsständen")
    assert {M.EINSTELLUNGEN[n].seed for n in ("basis", "basis_s2", "basis_s3")} == {1, 2, 3}
    steht("Lern-Zufalls-Seed 1 (bei Wiederholungen 2 und 3) mit 20 Läufen; Auswertung Zufalls-Seed 1000")
    steht("201 × 201 Knoten")
    assert orakel.QUADRATUR == 5


def test_eine_gute_politik_geht_verloren():
    k = drei("basis", "je_gut"), drei("basis", "verloren"), drei("basis", "ende_gut")
    assert k == ([20, 20, 20], [20, 19, 20], [17, 13, 14])
    steht(f"Alle {k[0][0]} von 20 Läufen hatten an mindestens einem Prüfpunkt eine gute Politik, und alle {k[1][0]} waren an einem späteren wieder nicht gut. Am Ende sind {k[2][0]} gut.")
    steht(f"Mit den Zufalls-Seeds 2 und 3 sind es am Ende {k[2][1]} und {k[2][2]}, verloren haben {k[1][1]} von 20 und {k[1][2]} von 20.")
    v = ev.pruefpunkt_vergleich(ev.reihe("basis"), ev.massstab())
    steht(f"Ab 20 000 Übergängen scheitern {v['nur_haenger']} der {v['nicht_gut']} nicht guten Lauf-Prüfpunkte allein daran")
    steht(f"ein Teil der Starts nicht ankommt (im Median {ev.ganz(v['fehlt_median'])} von 100, höchstens {v['fehlt_max']}).")
    assert v["nur_haenger"] > v["nicht_gut"] / 2                                                          # „Meist liegt es an nicht angekommenen Starts“
    steht(f"an nicht guten Prüfpunkten {ev.ganz(v['lern_nicht_gut'])} Schritte, an guten {ev.ganz(v['lern_gut'])}.")


def test_ohne_erkundung_gelernt():
    ende, verloren = drei("eps0", "ende_gut"), drei("eps0", "verloren")
    steht(f"sind am Ende {ende[0]}, {ende[1]} und {ende[2]} von 20 Läufen gut (Zufalls-Seeds 1, 2, 3)")
    steht(f"zwischenzeitlich verloren: {verloren[0]}, {verloren[1]} und {verloren[2]} von 20 Läufen")
    gut = np.array(ev.reihe("eps0")["gut"], bool)
    steht(f"zählt man mit Zufalls-Seed 1 nur {ev.je_gut_und_verloren(gut[1::2])[1]};")
    nicht = drei("eps0", "nicht_ende")
    steht(f"Mit ε = 0 gelernt fehlen am Ende gierig {nicht[0]}, {nicht[1]} und {nicht[2]} Starts.")


def test_haengende_fahrten():
    nicht = drei("basis", "nicht_ende")
    steht(f"Am Ende kommen gierig {nicht[0]} von 2 000 Starts nicht an (Zufalls-Seeds 2 und 3: {nicht[1]} und {nicht[2]}).")
    for s, n in zip(SEEDS, nicht):
        h = ev.haengefaelle("basis" + s)
        assert h == {"faelle": n, "am_regal": n, "am_ort": n}, s
        assert ev.stand_zahlen("basis" + s, 100_000, True)["nicht"] == 0, s
    steht("mindestens 90 % der Züge am Regal abgewiesen")
    steht("Mit ε = 0,05 beim Fahren kommen am Ende in dieser Auswertung (Zufalls-Seed 1000) alle 2 000 Starts an (alle drei Lern-Seeds).")
    g20, e20 = ev.stand_zahlen("basis", 20_000, False)["nicht"], ev.stand_zahlen("basis", 20_000, True)["nicht"]
    g10, e10 = ev.stand_zahlen("basis", 10_000, False)["nicht"], ev.stand_zahlen("basis", 10_000, True)["nicht"]
    steht(f"Nach 20 000 Übergängen fehlen gierig {ev.ganz(g20)} Starts, mit ε = 0,05 noch {ev.ganz(e20)}; nach 10 000 sind es {ev.ganz(g10)} und {ev.ganz(e10)}.")


def test_haengende_fahrten_liegen_an_verschiedenen_regalseiten():
    """„mit Zufalls-Seed 1 rechts und unten“: aus den Endorten der hängenden Fahrten."""
    def seite(x, y):
        x0, x1, y0, y1 = welt.FLAECHE_REGAL
        return min((("links", abs(x - x0)), ("rechts", abs(x - x1)), ("unten", abs(y - y0)), ("oben", abs(y - y1))), key=lambda p: p[1])[0]

    je = {s: {seite(f[3], f[4]) for f in ev.reihe("basis" + s)["haenger"]["faelle"]} for s in SEEDS}
    assert je[""] == {"rechts", "unten"}
    assert set.union(*je.values()) == {"links", "rechts", "unten", "oben"}
    steht("mit Zufalls-Seed 1 rechts und unten")


def test_schrittweite():
    namen = [C.ALPHA_REIHE[a] for a in C.ALPHA]
    steht("| α | 0,1 | 0,2 | 0,5 | 1,0 | 1,5 |")
    steht("| einmal gut | " + " | ".join(str(kz(n)["je_gut"]) for n in namen) + " |")
    steht("| am Ende gut | " + " | ".join(str(kz(n)["ende_gut"]) for n in namen) + " |")
    z = ev.reihe("a15")
    assert z["abgebrochen_bei"] == 40_000
    i = z["pruefpunkte"].index(40_000)
    assert all(w is None or w > 1e9 for w in z["max_w"][i])
    steht("nach 40 000 Übergängen liegt in jedem der 20 Läufe ein Gewicht über 10⁹")


def test_zeitplaene():
    for name, titel in (("basis", "α und ε fest"), ("a_faellt", "α fällt"), ("ae_faellt", "α und ε fallen")):
        zeile = (f"| {titel} | {pz(drei(name, 'wechsel_spaet'), 1)} | {pz(drei(name, 'schlecht_spaet'), 0)} | {pz(drei(name, 'zu_lang_spaet'), 0)} | "
                 + " / ".join(str(x) for x in drei(name, "ende_gut")) + " |")
        steht(zeile)
    assert M.TAU == 20_000 and M.EINSTELLUNGEN["ae_faellt"].tau_alpha == M.EINSTELLUNGEN["ae_faellt"].tau_eps == 20_000
    steht("geteilt durch 1 + Übergang / 20 000")
    zu_lang = [100 * x for x in drei("ae_faellt", "zu_lang_spaet")]
    steht(f"liegen {min(zu_lang):.0f} bis {max(zu_lang):.0f} % der späten Lauf-Prüfpunkte über dem 1,2-Fachen")
    fest, a, ae = (drei(n, "schlecht_spaet") for n in ("basis", "a_faellt", "ae_faellt"))
    assert all(x > y for x, y in zip(a, fest)) and all(x < y for x, y in zip(ae, fest))                # „Fallendes α und ε senkt beides“
    assert all(x < y for x, y in zip(drei("a_faellt", "wechsel_spaet"), drei("basis", "wechsel_spaet")))
    w = [ev.komma(100 * kz(n)["wechsel_spaet"], 1) for n in ("basis", "a_faellt", "ae_faellt")]
    steht(f"({w[0]} / {w[1]} / {w[2]} % mit Zufalls-Seed 1)")


def test_sarsa_gegen_q_learning():
    s, q = ev.summen("basis"), ev.summen("q")
    steht(f"Am Ende gut: SARSA {sum(s['ende_gut'])} von 60, Q-Learning {sum(q['ende_gut'])} von 60")
    assert not (min(s["ende_gut"]) > max(q["ende_gut"]) or min(q["ende_gut"]) > max(s["ende_gut"]))     # „die Bereiche je Seed überlappen“
    ww = [100 * x for x in q["wechsel_spaet"]], [100 * x for x in s["wechsel_spaet"]]
    assert max(ww[0]) < min(ww[1])
    steht(f"({ev.komma(min(ww[0]), 1)} bis {ev.komma(max(ww[0]), 1)} % gegen {ev.komma(min(ww[1]), 1)} bis {ev.komma(max(ww[1]), 1)} %)")
    bb = [100 * x for x in q["schlecht_spaet"]], [100 * x for x in s["schlecht_spaet"]]
    assert max(bb[0]) < min(bb[1])
    steht(f"({min(bb[0]):.0f} bis {max(bb[0]):.0f} % gegen {min(bb[1]):.0f} bis {max(bb[1]):.0f} %)")


def test_massstab_und_faustregel():
    from kts_daten import daten

    m = daten()["massstab"]
    assert m["gitter101"]["mittel_100"] == m["gitter201"]["mittel_100"] == m["massstab"]
    steht(f"im Mittel {ev.komma(m['massstab'], 2)} Schritte (101 × 101 und 201 × 201 Knoten gleich), auf 4 000 Starts {ev.komma(m['simulation_4000']['mittel'], 2)}")
    assert m["faustregel_100"]["angekommen"] == 100 and m["faustregel_4000"]["angekommen"] == 4000
    steht(f"braucht {ev.komma(m['faustregel_100']['mittel'], 2)} bzw. {ev.komma(m['faustregel_4000']['mittel'], 2)}")


def test_ohne_alpha_15_laeuft_nichts_davon():
    groesste = max(w for n in M.EINSTELLUNGEN if n != "a15" for zeile in ev.reihe(n)["max_w"] for w in zeile)
    assert groesste < 21 and all(M.EINSTELLUNGEN[n].alpha <= 1.0 for n in M.EINSTELLUNGEN if n != "a15")
    q_laeufe = [e for e in M.EINSTELLUNGEN.values() if e.verfahren == "q"]
    assert q_laeufe and all(e.alpha == 0.5 for e in q_laeufe)                                             # Q-Learning ist nur mit α = 0,5 gerechnet
    steht("In den SARSA-Läufen mit α bis 1,0 und den Q-Learning-Läufen mit α = 0,5 ist nichts davongelaufen (größtes Gewicht im Betrag unter 21)")
    steht(f"am Ende gut: {', '.join(str(x) for x in drei('basis', 'ende_gut'))} von 20")


def test_grenzen_kacheln_und_startwert():
    assert M.EINSTELLUNGEN["kacheln1"].kacheln == 1 and M.EINSTELLUNGEN["kacheln16"].kacheln == 16 and M.EINSTELLUNGEN["q0_100"].q0 == -100
    steht(f"(8 Raster) sind am Ende {kz('kacheln1')['ende_gut']} von 20 Läufen gut, mit 16 × 16 Kacheln nur {kz('kacheln16')['ende_gut']}")
    steht(f"Mit Startwert −100 statt 0 sind am Ende {kz('q0_100')['ende_gut']} statt {kz('basis')['ende_gut']} von 20 Läufen gut")


def test_port_und_python():
    steht("streamlit run app.py --server.port 9716")
    steht("Python 3.12")
