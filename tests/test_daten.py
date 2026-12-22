"""Die vorgerechneten Dateien: Vollständigkeit, Stichproben neu gerechnet (bitgleich), App-Fahrten stimmen mit den gespeicherten Zählungen überein.

Den vollständigen Vergleich (rund 25 Minuten) macht `python tools/erzeuge_daten.py --check`."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import kts_auswerten as aus
import kts_daten as D
import kts_evaluation as ev
import kts_messung as M
import kts_orakel as orakel

ROOT = Path(__file__).resolve().parent.parent


def test_alle_einstellungen_und_pruefpunkte_sind_da():
    reihen = D.daten()["reihen"]
    assert set(reihen) == set(M.EINSTELLUNGEN)
    for name, z in reihen.items():
        assert z["pruefpunkte"] == list(M.PRUEFPUNKTE), name
        for feld in ("an", "mittel", "gut", "lern_median", "lern_fahrten", "max_w", "wechsel"):
            assert len(z[feld]) == len(M.PRUEFPUNKTE), (name, feld)
        halt = z["abgebrochen_bei"]
        assert (halt is not None) == (name == "a15"), name             # nur α = 1,5 läuft davon
        assert z["wechsel"][0] is None
        assert all((w is None) == (halt is not None and p > halt) for p, w in zip(z["pruefpunkte"][1:], z["wechsel"][1:])), name
        assert all(len(x) == M.LAEUFE for x in z["an"])
        assert (set(z["mit_eps_fahren"]) == {str(s) for s in M.STAENDE}) == (name in M.EPS_FAHR_MESSEN), name


def test_gewichte_fuer_die_gespeicherten_einstellungen():
    for name in M.GESPEICHERT:
        for stand in M.STAENDE:
            W = D.gewichte(name, stand)
            assert W.shape == (M.LAEUFE, 648, 4) and np.isfinite(W).all()


@pytest.mark.parametrize("name", ["basis", "eps0", "q", "a_faellt"])
def test_erster_pruefpunkt_neu_gerechnet_ist_bitgleich(name):
    zeilen, gewichte = M.messe(name, D.daten()["massstab"]["massstab"], pruefpunkte=(5_000,), mit_gewichten=True)
    gespeichert = D.daten()["reihen"][name]
    for feld in ("an", "mittel", "gut", "lern_median", "lern_fahrten", "max_w"):
        assert zeilen[feld][0] == gespeichert[feld][0], feld
    if name in M.GESPEICHERT:
        assert np.array_equal(gewichte[5_000].astype(np.float64), D.gewichte(name, 5_000))


@pytest.mark.parametrize("name", list(M.GESPEICHERT))
@pytest.mark.parametrize("eps", [0.0, 0.05])
def test_fahrten_mit_den_gespeicherten_gewichten_treffen_die_gespeicherten_zaehlungen(name, eps):
    """Was die App live fährt, ist genau das, was in den Messreihen steht (alle Stände, alle Läufe)."""
    mass = ev.massstab()
    for stand in M.STAENDE:
        erg = aus.fahre(D.gewichte(name, stand), 8, 8, eps=eps)
        k = aus.kennzahlen(erg["angekommen"], erg["schritte"], mass)
        soll = ev.stand_zahlen(name, stand, eps > 0)
        assert k["angekommen"].tolist() == soll["an"], stand
        assert int(k["gut"].sum()) == soll["gut"], stand


def test_einzelfahrt_wie_in_der_app_gleich_dem_lauf_im_stapel():
    W = D.gewichte("basis", 100_000)
    alle = aus.fahre(W, 8, 8, eps=0.05)
    for lauf in (1, 7, 20):
        einzeln = aus.fahre(W[lauf - 1:lauf], 8, 8, eps=0.05, laeufe_nr=[lauf - 1])
        assert np.array_equal(einzeln["schritte"][0], alle["schritte"][lauf - 1])


def test_massstab_neu_gerechnet_stimmt():
    soll = D.daten()["massstab"]
    starts = aus.startpunkte()
    G = orakel.Gitter(101)
    V, _, _ = G.wertiteration()
    an, s = orakel.fahre_mit(lambda p: G.aktion(V, p), starts, aus.SEED_FAHRT)
    assert an.all() and s.mean() == pytest.approx(soll["gitter101"]["mittel_100"], abs=1e-6)
    assert soll["gitter101"]["mittel_100"] == pytest.approx(soll["gitter201"]["mittel_100"], abs=0.3)
    assert soll["massstab"] == soll["gitter201"]["mittel_100"]
    an_f, s_f = orakel.fahre_mit(orakel.faustregel, starts, aus.SEED_FAHRT)
    assert an_f.all() and s_f.mean() == pytest.approx(soll["faustregel_100"]["mittel"], abs=1e-9)


def test_pruefwerkzeug_findet_abweichungen():
    spec = importlib.util.spec_from_file_location("erzeuge_daten", ROOT / "tools" / "erzeuge_daten.py")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    fehler = []
    modul.vergleiche({"a": [1, 2.0, None], "b": {"c": 3}}, {"a": [1, 2.0, None], "b": {"c": 3}}, "x", fehler)
    assert fehler == []
    modul.vergleiche({"a": [1, 2.0]}, {"a": [1, 2.5]}, "x", fehler)
    modul.vergleiche({"a": 1}, {"b": 1}, "y", fehler)
    modul.vergleiche([1], [1, 2], "z", fehler)
    modul.vergleiche(5.0, 5.0000001, "t", fehler, toleranz=1e-6)
    assert len(fehler) == 3
