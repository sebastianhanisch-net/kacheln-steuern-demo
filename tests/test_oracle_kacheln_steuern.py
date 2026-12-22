"""Orakel: die schnelle Lernschleife gegen eine einfache Referenz; die Gierig-Fahrt gegen eine zweite einfache Schleife; der Maßstab gegen eine Simulation.

Die Referenz rechnet EINEN Lauf Schritt für Schritt, mit dichten Merkmalen (`welt.merkmale_flaeche`), dem einfachen `welt.flaeche_schritt` (Rauschen
je Schritt neu gewürfelt) und eigener Aktionswahl; sie teilt mit der schnellen Fassung nur die Welt und die Zufallsquelle. Der Vergleich ist bitgenau
(kein pytest.approx): beide summieren die aktiven Gewichte in derselben Reihenfolge."""

import numpy as np
import pytest

import kts_auswerten as aus
import kts_lernen as lern
import kts_orakel as orakel
import kts_rng as fa_rng
import kts_welt as welt


def aktive(pos, kacheln, lagen) -> list:
    """Stellen der Einsen der dichten Merkmale, in Lage-Reihenfolge."""
    return [int(i) for i in np.flatnonzero(welt.merkmale_flaeche(pos, kacheln, lagen)[0])]


def addiere(werte):
    """Der Reihe nach addieren; das eingebaute `sum()` rechnet seit Python 3.12 kompensiert, also anders."""
    s = 0.0
    for x in werte:
        s += x
    return s


def referenz_q(W, ids):
    return [addiere(W[a][i] for i in ids) for a in range(4)]


def referenz_wahl(e, q, lauf, t, eps):
    u = float(fa_rng.uniform(e.seed, welt.STROM_ERKUNDEN, lauf, t))
    if u < eps:
        return int(fa_rng.ganzzahl(e.seed, welt.STROM_AKTION, lauf, t, 4))
    beste = max(q)
    kandidaten = [a for a in range(4) if q[a] == beste]
    g = float(fa_rng.uniform(e.seed, welt.STROM_GLEICHSTAND, lauf, t))
    return kandidaten[int(g * len(kandidaten))]


def referenz_lerne(e, schritte, lauf):
    F = lern.merkmalszahl(e.kacheln, e.lagen)
    W = [[e.q0 / e.lagen] * F for _ in range(4)]
    episode, dauer = 0, 0
    pos = welt.flaeche_start(e.seed, lauf, episode)
    ids = aktive(pos, e.kacheln, e.lagen)
    a = referenz_wahl(e, referenz_q(W, ids), lauf, 0, e.eps)
    laengen = []
    for t in range(schritte):
        al = e.alpha / (1.0 + t / e.tau_alpha) if e.tau_alpha else e.alpha
        ep = e.eps / (1.0 + t / e.tau_eps) if e.tau_eps else e.eps
        neu, belohnung, fertig = welt.flaeche_schritt(e.seed, lauf, t, pos, a)
        fertig = bool(fertig)
        ids_neu = aktive(neu, e.kacheln, e.lagen)
        q_neu = referenz_q(W, ids_neu)
        a_neu = referenz_wahl(e, q_neu, lauf, t + 1, ep)
        ziel = q_neu[a_neu] if e.verfahren == "sarsa" else max(q_neu)
        q_alt = addiere(W[a][i] for i in ids)
        delta = float(belohnung) + (0.0 if fertig else ziel) - q_alt
        for i in ids:
            W[a][i] += (al / e.lagen) * delta
        pos, ids, a = neu, ids_neu, a_neu
        dauer += 1
        if fertig or dauer >= e.cap:
            laengen.append(dauer)
            dauer = 0
            episode += 1
            pos = welt.flaeche_start(e.seed, lauf, episode)
            ids = aktive(pos, e.kacheln, e.lagen)
            a = referenz_wahl(e, referenz_q(W, ids), lauf, t + 1, ep)
    return np.array(W).T, laengen


FAELLE = [
    ("sarsa", lern.Einstellung(), 2, 6000),
    ("q", lern.Einstellung(verfahren="q"), 0, 6000),
    ("fallend", lern.Einstellung(tau_alpha=500, tau_eps=500), 1, 4000),
    ("pessimistisch", lern.Einstellung(q0=-100.0, cap=300), 1, 4000),
    ("grob", lern.Einstellung(kacheln=2, lagen=3, seed=5), 0, 4000),
]


@pytest.mark.parametrize("name,e,lauf,schritte", FAELLE, ids=[f[0] for f in FAELLE])
def test_schnelle_lernschleife_gleich_der_einfachen_referenz(name, e, lauf, schritte):
    pruef = [schritte // 2, schritte]
    stände = list(lern.lerne(e, schritte, pruef, laeufe=lauf + 1))
    W_ref, laengen_ref = referenz_lerne(e, schritte, lauf)
    W_schnell = stände[-1][1][lauf]
    assert np.array_equal(W_schnell, W_ref)
    assert [x for st in stände for x in st[2][lauf]] == laengen_ref
    assert np.abs(W_ref).max() > 0


def test_der_lauf_haengt_nicht_von_den_anderen_laeufen_ab():
    """Vektorisierung: Lauf 3 allein gerechnet (als letzter von vier) ergibt dasselbe wie Lauf 3 unter zwanzig."""
    e = lern.Einstellung()
    viele = list(lern.lerne(e, 3000, [3000], laeufe=20))[-1][1]
    wenige = list(lern.lerne(e, 3000, [3000], laeufe=4))[-1][1]
    assert np.array_equal(viele[:4], wenige)


def test_neustarts_ueber_den_block_hinaus(monkeypatch):
    """Die Startpunkte werden blockweise vorgezogen und bei Bedarf verlängert: mit winzigem Block muss dasselbe herauskommen."""
    e = lern.Einstellung(cap=20)
    mit_grossem = list(lern.lerne(e, 1500, [1500], laeufe=3))[-1][1]
    monkeypatch.setattr(lern, "BLOCK", 7)
    mit_kleinem = list(lern.lerne(e, 1500, [1500], laeufe=3))[-1][1]
    assert np.array_equal(mit_grossem, mit_kleinem)


def test_bei_eps_null_sind_sarsa_und_q_learning_dasselbe():
    a = list(lern.lerne(lern.Einstellung(eps=0.0), 4000, [4000], laeufe=4))[-1][1]
    b = list(lern.lerne(lern.Einstellung(eps=0.0, verfahren="q"), 4000, [4000], laeufe=4))[-1][1]
    assert np.array_equal(a, b)


def test_mit_erkundung_sind_sarsa_und_q_learning_verschieden():
    a = list(lern.lerne(lern.Einstellung(), 4000, [4000], laeufe=4))[-1][1]
    b = list(lern.lerne(lern.Einstellung(verfahren="q"), 4000, [4000], laeufe=4))[-1][1]
    assert not np.array_equal(a, b)


def referenz_fahrt(W, kacheln, lagen, start, nr, grenze=400):
    """Gierige Fahrt eines Laufs von einem Start, Rauschen aus Startnummer und Schritt (Zufalls-Seed der Auswertung)."""
    pos = start.copy()
    for t in range(grenze):
        q = W.T @ welt.merkmale_flaeche(pos, kacheln, lagen)[0]
        a = int(np.argmax(q))
        pos, _, fertig = welt.flaeche_schritt(aus.SEED_FAHRT, nr, t, pos, a)
        if bool(fertig):
            return True, t + 1
    return False, grenze


def test_auswertung_gleich_einer_einfachen_fahrt():
    W = list(lern.lerne(lern.Einstellung(), 30_000, [30_000], laeufe=2))[-1][1].astype(np.float32).astype(np.float64)
    erg = aus.fahre(W, 8, 8, starts=12)
    starts = aus.startpunkte(12)
    for lauf in range(2):
        for nr in range(12):
            an, n = referenz_fahrt(W[lauf], 8, 8, starts[nr], nr)
            assert (bool(erg["angekommen"][lauf, nr]), int(erg["schritte"][lauf, nr])) == (an, n), (lauf, nr)


def test_gitter_maszstab_liegt_unter_der_faustregel_und_nahe_an_der_luftlinie():
    """Zweiter Rechenweg zum Gitterwert: Simulation der daraus folgenden Politik. Grenzen: die Faustregel (hoch, dann rechts) darf nicht besser sein,
    und weniger als die Manhattan-Strecke vom Start zum Ziel geteilt durch die Schrittlänge (samt Rauschen) geht nicht."""
    G = orakel.Gitter(61)
    V, durch, rest = G.wertiteration()
    assert rest < 1e-9 and durch < 5000
    starts = aus.startpunkte(200)
    an, s = orakel.fahre_mit(lambda p: G.aktion(V, p), starts, aus.SEED_FAHRT)
    an_f, s_f = orakel.fahre_mit(orakel.faustregel, starts, aus.SEED_FAHRT)
    assert an.all() and an_f.all()
    untergrenze = (np.maximum(welt.FLAECHE_ZIEL - starts, 0.0).sum(axis=1) / (welt.FLAECHE_SCHRITT + welt.FLAECHE_RAUSCHEN)).mean()
    assert untergrenze < s.mean() <= s_f.mean()
    assert G.wert(V, starts).mean() == pytest.approx(s.mean(), abs=1.0)


def test_gitter_uebergaenge_haben_zeilensumme_hoechstens_eins():
    G = orakel.Gitter(31)
    for spalte, gew in G.uebergaenge():
        assert spalte.min() >= 0 and spalte.max() < G.N
        assert gew.min() >= 0
        assert np.all(gew.sum(axis=1) <= 1.0 + 1e-9)
