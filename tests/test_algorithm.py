"""Welt, Merkmale, Lernschritt und Wahl: an Handrechnungen und gegen die einfache Fassung."""

from fractions import Fraction as F

import numpy as np
import pytest

import kts_auswerten as aus
import kts_lernen as lern
import kts_rng as rng
import kts_welt as welt


def test_handbeispiel_ein_sarsa_schritt_mit_zwei_lagen():
    """Von Hand (Brüche): 2 Raster, α = 1/2, alles 0, Belohnung −1, nächste Schätzung 0 -> δ = −1; jedes aktive Gewicht bekommt α/2·δ = −1/4,
    die Schätzung rückt um α·δ = −1/2."""
    alpha, r, q_neu, alt = F(1, 2), F(-1), F(0), [F(0), F(0)]
    delta = r + q_neu - sum(alt)
    neu = [x + alpha / 2 * delta for x in alt]
    assert neu == [F(-1, 4), F(-1, 4)] and sum(neu) == F(-1, 2)

    e = lern.Einstellung(lagen=2, alpha=0.5, eps=0.0)
    t, W, _ = next(lern.lerne(e, 1, [1], laeufe=1))
    belegt = W[0][W[0] != 0]
    assert t == 1
    assert sorted(float(x) for x in belegt) == [float(F(-1, 4))] * 2
    assert float(W[0].sum(axis=0).max()) == 0.0 and float(W[0].sum(axis=0).min()) == float(F(-1, 2))     # eine Richtung wurde angepasst


def test_splitmix64_referenzwerte():
    def rein(seed, i):
        m = (1 << 64) - 1
        z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
        return z ^ (z >> 31)

    assert tuple(int(x) for x in rng.splitmix_u64(0, [0, 1, 2])) == rng.REFERENZ_SEED0 == tuple(rein(0, i) for i in range(3))
    for seed in (1, 1000, 2002):
        for i in (0, 5, (31 << 48) | (3 << 32) | 7):
            assert int(rng.splitmix_u64(seed, i)) == rein(seed, i)


@pytest.mark.parametrize("kacheln,lagen", [(8, 8), (1, 8), (16, 8), (2, 3), (8, 1)])
def test_kachelindizes_gleich_den_einsen_der_dichten_merkmale(kacheln, lagen):
    pos = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 0.25], [0.999, 0.001], [0.35, 0.75]] + [[i / 17, (3 * i % 17) / 17] for i in range(17)])
    dicht = welt.merkmale_flaeche(pos, kacheln, lagen)
    idx = lern.kachel_index(pos, kacheln, lagen)
    eigen = np.zeros_like(dicht)
    np.put_along_axis(eigen, idx, 1.0, axis=1)
    assert np.array_equal(eigen, dicht)
    assert (dicht.sum(axis=1) == lagen).all()
    assert idx.max() < lern.merkmalszahl(kacheln, lagen)


def test_summe_ist_die_reihenfolge_der_lagen():
    v = np.array([1e16, 1.0, -1e16, 1.0]).reshape(4, 1)
    assert lern.summe(v, 0)[0] == ((1e16 + 1.0) + -1e16) + 1.0 == 1.0


def test_bewege_ist_flaeche_schritt_mit_vorgezogenem_rauschen():
    pos = np.array([[0.1, 0.1], [0.34, 0.5], [0.99, 0.99], [0.5, 0.2], [0.0, 0.0]])
    akt = np.array([0, 1, 1, 0, 3])
    for t in range(5):
        a, _, fa = welt.flaeche_schritt(7, np.arange(5), t, pos, akt)
        b, fb, _ = welt.bewege(pos, akt, welt.rauschen(7, np.arange(5), t))
        assert np.array_equal(a, b) and np.array_equal(fa, fb)


def test_regal_weist_den_zug_ab_und_die_wand_klemmt():
    null = np.zeros((2, 2))
    neu, fertig, regal = welt.bewege(np.array([[0.34, 0.5], [0.99, 0.02]]), np.array([1, 1]), null)
    assert regal.tolist() == [True, False]
    assert neu[0].tolist() == [0.34, 0.5]                    # abgewiesen: bleibt stehen
    assert neu[1].tolist() == [1.0, 0.02]                    # Wand: geklemmt
    assert not fertig.any()


def test_ziel_ist_ab_0_9_in_beiden_richtungen():
    pos = np.array([[0.9, 0.9], [0.9, 0.8999], [1.0, 1.0]])
    assert welt.im_ziel(pos).tolist() == [True, False, True]


def test_start_im_quadrat_und_je_lauf_verschieden():
    s = welt.flaeche_start(1, np.arange(20), 0)
    assert s.shape == (20, 2) and s.min() >= 0 and s.max() < welt.START_SEITE
    assert len({tuple(x) for x in s}) == 20


def test_waehle_gierig_zufaellig_und_bei_gleichstand():
    q = np.array([[1.0, 3.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 5.0, 5.0, 1.0]])
    uc = np.array([0.9, 0.9, 0.9])
    za = np.array([3, 3, 3])
    ug = np.array([0.0, 0.0, 0.999])
    assert lern.waehle(q, uc, za, ug, 0.1).tolist() == [1, 0, 2]          # gierig; Gleichstand: ug wählt unter den besten (0 -> erste, ~1 -> letzte)
    assert lern.waehle(q, np.array([0.0, 0.0, 0.0]), za, ug, 0.1).tolist() == [3, 3, 3]     # ε-Münze: zufällige Richtung


def test_gleichstand_wird_ueber_alle_besten_gleich_verteilt():
    q = np.zeros((4000, 4))
    u = rng.uniform(3, 36, np.arange(4000), 0)
    a = lern.waehle(q, np.ones(4000), np.zeros(4000, int), u, 0.1)
    assert np.bincount(a, minlength=4).min() > 900


def test_fahre_waehlt_bei_gleichstand_die_erste_richtung_und_haelt_die_grenze():
    W = np.zeros((1, lern.merkmalszahl(8, 8), 4))
    erg = aus.fahre(W, 8, 8, starts=5, grenze=30, spur=True)
    # alle Schätzungen 0 -> immer "hoch"; kein Start kommt an (die Fahrt endet oben an der Wand links)
    assert not erg["angekommen"].any()
    assert (erg["schritte"] == 30).all()
    assert erg["orte"].shape == (31, 5, 2)
    assert np.allclose(erg["orte"][-1, :, 1], 1.0, atol=0.02)
    assert erg["abgewiesen"].shape == (30, 5)


def test_fahrten_sind_gepaart_und_wiederholbar():
    n = 2 * lern.merkmalszahl(8, 8) * 4
    W = (rng.splitmix_u64(0, np.arange(n)) / 2.0 ** 64).reshape(2, -1, 4)     # beliebige Eingabegewichte
    a = aus.fahre(W, 8, 8, starts=20)
    b = aus.fahre(np.stack([W[0], W[0]]), 8, 8, starts=20)
    assert np.array_equal(b["schritte"][0], b["schritte"][1])
    assert np.array_equal(a["schritte"][0], b["schritte"][0])


def test_fahren_mit_erkundung_haengt_am_lauf_und_nicht_an_der_reihenfolge():
    W = list(lern.lerne(lern.Einstellung(), 6000, [6000], laeufe=3))[-1][1]
    alle = aus.fahre(W, 8, 8, eps=0.05, starts=10)
    allein = aus.fahre(W[2:3], 8, 8, eps=0.05, laeufe_nr=[2], starts=10)
    assert np.array_equal(alle["schritte"][2], allein["schritte"][0])


def test_kennzahlen_ohne_ankunft_und_grenze_von_gut():
    an = np.array([[False, False], [True, True]])
    n = np.array([[400, 400], [40, 40]])
    k = aus.kennzahlen(an, n, massstab=100 / 3.0)
    assert k["angekommen"].tolist() == [0, 2] and np.isnan(k["mittel"][0]) and k["gut"].tolist() == [False, True]
    assert aus.kennzahlen(an[1:], np.array([[41, 40]]), 33.0)["gut"].tolist() == [False]      # 40,5 > 1,2 * 33
    assert aus.kennzahlen(an[1:], np.array([[40, 39]]), 33.0)["gut"].tolist() == [True]       # 39,5 <= 39,6


def test_politikwechsel_und_probepunkte():
    p = aus.probepunkte()
    assert len(p) < 900 and not (welt.im_regal(p) | welt.im_ziel(p)).any()
    a = np.array([[0, 1, 2, 3]])
    b = np.array([[0, 2, 2, 0]])
    assert aus.politikwechsel(a, b).tolist() == [0.5]


def test_haengende_starts_zaehlt_die_abgewiesenen_zuege():
    orte = np.zeros((5, 2, 2))
    abg = np.zeros((4, 2), bool)
    abg[:, 1] = True
    erg = {"angekommen": np.array([[True, False]]), "orte": orte, "abgewiesen": abg}
    assert aus.haengende_starts(erg, fenster=4) == [(1, 1.0, 0.0)]
