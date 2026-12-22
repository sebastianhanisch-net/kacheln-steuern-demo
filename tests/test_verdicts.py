"""Verdikte (reine Funktionen in kts_evaluation.py) an handgesetzten Werten: Zweige, Schwellen und jede Zahl im Text."""

import numpy as np

import kts_evaluation as ev

GESAMT = {"nicht": 13, "vollstaendig": 17}


def test_je_gut_und_verloren_von_hand():
    gut = np.array([[0, 1, 0, 1],
                    [1, 1, 0, 0],
                    [1, 0, 0, 1]], bool)
    # Lauf 0: ab Zeile 1 immer gut; Lauf 1: gut, dann nicht mehr; Lauf 2: nie; Lauf 3: gut, zwischendurch nicht, am Ende wieder
    assert ev.je_gut_und_verloren(gut) == (3, 2)


def test_verdict_fahrt_haengt_ist_eine_warnung_mit_zahlen():
    art, text = ev.verdict_fahrt(97, 40.0, 33.0, GESAMT, False)
    assert art == "warning" and "3 von 100 Starts kommen nicht an" in text and "gierig" in text
    assert "13 von 2 000 Starts" in text and "17 von 20 Läufen" in text


def test_verdict_fahrt_zu_langsam_ist_info_und_gut_ist_erfolg():
    art, text = ev.verdict_fahrt(100, 40.0, 33.0, GESAMT, True)
    assert art == "info" and "40,0 Schritte" in text and "Erkundung beim Fahren" in text
    art, text = ev.verdict_fahrt(100, 39.6, 33.0, GESAMT, False)             # genau 1,2 x Maßstab zählt noch als gut
    assert art == "success" and "39,6 Schritten" in text and "33,0" in text


def _kz(**kw):
    basis = {"je_gut": 20, "verloren": 0, "ende_gut": 20, "angekommen_ende": 2000, "wechsel_spaet": 0.2, "schlecht_spaet": 0.3}
    return {**basis, **kw}


def test_verdict_bleiben_die_drei_zweige():
    art, text = ev.verdict_bleiben(_kz(je_gut=19, verloren=11, ende_gut=17))
    assert art == "warning" and "19 von 20" in text and "11 davon" in text and "17 von 20" in text
    assert ev.verdict_bleiben(_kz())[0] == "success"
    art, text = ev.verdict_bleiben(_kz(je_gut=0, angekommen_ende=12))
    assert art == "warning" and "12 von 2 000" in text


def test_verdict_bleiben_davongelaufene_gewichte():
    art, text = ev.verdict_bleiben(_kz(je_gut=1, ende_gut=0, davon=35_000))
    assert art == "warning" and "35 000 Übergängen" in text and "über 10⁹" in text and "1 von 20" in text


def test_verdict_beruhigung_vergleicht_mit_fest():
    fest = _kz(wechsel_spaet=0.2, schlecht_spaet=0.3)
    assert ev.verdict_beruhigung("fest", fest, fest)[0] == "info"
    art, text = ev.verdict_beruhigung("ae", _kz(wechsel_spaet=0.05, schlecht_spaet=0.0), fest)
    assert art == "success" and "5,0 %" in text and "20,0 %" in text
    assert ev.verdict_beruhigung("a", _kz(wechsel_spaet=0.05, schlecht_spaet=0.3), fest)[0] == "info"
    art, text = ev.verdict_beruhigung("a", _kz(wechsel_spaet=0.05, schlecht_spaet=0.4), fest)
    assert art == "warning" and "mehr schlechte Prüfpunkte" in text
    assert ev.verdict_beruhigung("a", _kz(wechsel_spaet=0.2, schlecht_spaet=0.0), fest)[0] == "warning"


def test_verdict_verfahren_nennt_ueberlappung_oder_richtung():
    def s(ende, wechsel=(0.2, 0.2, 0.2), schlecht=(0.3, 0.3, 0.3)):
        return {"laeufe": 60, "ende_gut": ende, "je_gut": [20, 20, 20], "verloren": [1, 2, 3], "wechsel_spaet": list(wechsel), "schlecht_spaet": list(schlecht)}

    art, text = ev.verdict_verfahren(s([17, 18, 19]), s([10, 11, 12]))
    assert art == "info" and "54 von 60" in text and "33 von 60" in text and "Bei jedem der drei Seeds hat SARSA" in text
    assert "Q-Learning hat hier" not in text
    _, text = ev.verdict_verfahren(s([10, 11, 12]), s([17, 18, 19]))
    assert "Bei jedem der drei Seeds hat Q-Learning" in text
    _, text = ev.verdict_verfahren(s([10, 15, 20]), s([14, 16, 17]))
    assert "überlappen" in text and "10 bis 20" in text and "14 bis 17" in text and "seltener" not in text
    _, text = ev.verdict_verfahren(s([10, 11, 12]), s([10, 11, 12], wechsel=(0.1, 0.11, 0.12), schlecht=(0.2, 0.2, 0.31)))
    assert "wechselt die Politik seltener bei Q-Learning" in text and "10 % bis 12 %" in text and "weniger Prüfpunkte" not in text


def test_pruefpunkt_vergleich_und_mittel_mit_nichtankunft_von_hand():
    zeilen = {
        "pruefpunkte": [5_000, 20_000, 25_000],
        "gut": [[False, False], [False, True], [False, False]],
        "an": [[0, 0], [99, 100], [50, 100]],
        "mittel": [[None, None], [35.0, 34.0], [35.0, 90.0]],
        "lern_median": [[500.0, 500.0], [38.0, 37.0], [40.0, 41.0]],
    }
    m = ev.mittel_mit_nichtankunft(zeilen)
    assert m[0].tolist() == [400.0, 400.0] and m[1].tolist() == [38.65, 34.0]          # (99·35 + 400) / 100
    v = ev.pruefpunkt_vergleich(zeilen, 33.0)
    # ab 20 000: drei nicht gute Lauf-Prüfpunkte, davon zwei nur wegen Hängern (Mittel 35 <= 39,6); 90 Schritte ist zu langsam
    # die zwei „nur Hänger“-Fälle: 99 und 50 angekommene Starts, es fehlen also 1 und 50
    assert v == {"nicht_gut": 3, "nur_haenger": 2, "fehlt_median": 25.5, "fehlt_max": 50, "lern_nicht_gut": 40.0, "lern_gut": 37.0}


def test_text_haenger_beschreibt_die_gezeigte_fahrt():
    ende = {"faelle": 13, "am_regal": 13, "am_ort": 13}
    text = ev.text_haenger(ende, {"faelle": 6, "am_regal": 6}, "ε = 0,1 (erkundet)")
    assert "in allen 20 Läufen zusammen 13 Starts" in text and "stehen 6 ✕" in text and "liegen also am Rand des Regals" in text
    text = ev.text_haenger(ende, {"faelle": 100, "am_regal": 45}, "ε = 0,1 (erkundet)")        # früher Stand: nicht alle am Regal
    assert "stehen 100 ✕" in text and "bei 45 davon" in text and "die übrigen nicht" in text and "liegen also am Rand" not in text
    text = ev.text_haenger(ende, {"faelle": 0, "am_regal": 0}, "ε = 0,1 (erkundet)")
    assert "✕" not in text and "kommen alle Starts an" in text
    leer = {"faelle": 0, "am_regal": 0, "am_ort": 0}
    text = ev.text_haenger(leer, {"faelle": 3, "am_regal": 3}, "ε = 0 (nur gierig)")           # am Ende keine Hänger, in der gezeigten Fahrt schon
    assert "keine hängende Fahrt" in text and "stehen 3 ✕" in text


def test_delta_schritte_vergleicht_nur_bei_allen_starts():
    assert ev.delta_schritte(100, 35.0, 33.0) == ("+2,0 gegen Maßstab", "inverse")
    assert ev.delta_schritte(94, 31.0, 33.0) == ("kein Vergleich: 6 Starts ohne Ankunft", "off")
    assert ev.delta_schritte(0, float("nan"), 33.0) == ("kein Start kommt an", "off")


def test_komma_und_prozent():
    assert ev.komma(1234.56, 1) == "1 234,6" and ev.ganz(2000) == "2 000" and ev.prozent(0.1234, 1) == "12,3 %"
