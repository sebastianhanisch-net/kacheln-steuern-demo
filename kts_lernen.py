"""SARSA und Q-Learning mit Kachelmerkmalen, schnell und in allen Läufen zugleich (nur numpy).

Je Zeitschritt macht jeder Lauf einen Übergang. Die Gewichte liegen als Tabelle (Läufe · Merkmale, 4 Aktionen); je Ort sind `lagen` Merkmale 1,
der Schätzwert ist ihre Summe, und jedes aktive Gewicht bekommt α/lagen · δ. Gerechnet wird nur mit Grundrechenarten und Vergleichen in fester
Reihenfolge, damit Ergebnisse auf jeder Plattform bitgleich sind. Die einfache Referenz (eine Schleife je Lauf, dichte Merkmale) steht in den Tests.

Auf den ersten Blick ungewohnt: Die Aktion für den nächsten Schritt wird in beiden Verfahren VOR der Aktualisierung aus den alten Gewichten gewählt;
SARSA rechnet mit dem Wert dieser gewählten Aktion, Q-Learning mit dem größten Wert. Bei ε = 0 sind beide deshalb exakt dasselbe."""

from dataclasses import dataclass

import numpy as np

import kts_rng as fa_rng
import kts_welt as welt

BLOCK = 2000


@dataclass(frozen=True)
class Einstellung:
    """Was ein Training festlegt. tau_alpha/tau_eps = 0: fest; sonst α/(1 + t/tau_alpha) bzw. ε/(1 + t/tau_eps)."""
    verfahren: str = "sarsa"      # "sarsa" oder "q"
    alpha: float = 0.5
    eps: float = 0.1
    q0: float = 0.0               # Anfangswert jedes Schätzwerts (Gewichte q0 / lagen)
    kacheln: int = 8
    lagen: int = 8
    tau_alpha: int = 0
    tau_eps: int = 0
    seed: int = 1
    cap: int = 1000               # Abbruch einer Fahrt beim Training (mit Weiterschätzen am Abbruchort)


def merkmalszahl(kacheln: int, lagen: int) -> int:
    return lagen * (kacheln + 1) * (kacheln + 1)


def kachel_index(pos, kacheln: int, lagen: int) -> np.ndarray:
    """Nummern der aktiven Merkmale (…, lagen): je Lage genau eine Kachel. Dasselbe wie die Stellen der Einsen in `welt.merkmale_flaeche`."""
    k = np.arange(lagen)
    dx = k / lagen
    dy = (3 * k % lagen) / lagen
    breite = kacheln + 1
    x, y = pos[..., 0], pos[..., 1]
    ix = np.minimum((x[..., None] * kacheln + dx).astype(np.int64), kacheln)     # pos >= 0, darum nur die obere Grenze
    iy = np.minimum((y[..., None] * kacheln + dy).astype(np.int64), kacheln)
    return k * breite * breite + ix * breite + iy


def summe(v: np.ndarray, achse: int) -> np.ndarray:
    """Summe entlang einer Achse streng der Reihe nach (Element für Element). `np.add.reduce` darf je nach Form paarweise addieren; dann
    hinge das letzte Bit an der Zahl der Läufe. `accumulate` ist per Definition sequentiell."""
    return np.add.accumulate(v, axis=achse).take(-1, axis=achse)


def waehle(q, uc, za, ug, eps):
    """ε-gierige Wahl je Lauf; bei Gleichstand entscheidet ug gleichmäßig zwischen den besten Aktionen."""
    gier = q.argmax(axis=1)
    gleich = q == q[np.arange(len(q)), gier][:, None]
    if np.count_nonzero(gleich) > len(q):                      # irgendwo teilen sich Aktionen den größten Wert
        n = gleich.sum(axis=1)
        k = (ug * n).astype(np.int64)
        gier = (np.cumsum(gleich, axis=1) > k[:, None]).argmax(axis=1)
    return np.where(uc < eps, za, gier)


def zufallsblock(seed: int, lauf: np.ndarray, t0: int):
    """Die Würfe der Schritte t0 … t0+BLOCK-1 (Schritt × Lauf): Rauschen, ε-Münze, Zufallsaktion, Gleichstand."""
    ts = np.arange(t0, t0 + BLOCK)[:, None]
    l = lauf[None, :]
    return (welt.rauschen(seed, l, ts), fa_rng.uniform(seed, welt.STROM_ERKUNDEN, l, ts),
            fa_rng.ganzzahl(seed, welt.STROM_AKTION, l, ts, 4), fa_rng.uniform(seed, welt.STROM_GLEICHSTAND, l, ts))


def lerne(e: Einstellung, schritte: int, pruefpunkte, laeufe: int = 20):
    """Generator: liefert bei jedem Prüfpunkt (Zahl der Übergänge) das Tupel (t, W, längen).

    W hat die Form (laeufe, merkmale, 4) und ist eine Kopie. längen ist je Lauf die Liste der Fahrtlängen beim Lernen, die seit dem letzten Prüfpunkt
    beendet wurden (abgebrochene Fahrten zählen mit ihrer Länge). Intern liegen die Merkmalsnummern als (lagen, laeufe), damit die Summe über die
    Lagen entlang der ersten Achse läuft (in Reihenfolge Lage 0, 1, …) und jeder Schritt wenige Array-Operationen braucht."""
    pruefpunkte = sorted(set(int(p) for p in pruefpunkte))
    m, lagen, k, f = laeufe, e.lagen, e.kacheln, merkmalszahl(e.kacheln, e.lagen)
    lauf = np.arange(m)
    W = np.full((m * f, 4), e.q0 / lagen, dtype=np.float64)
    flach = W.reshape(-1)
    breite = k + 1
    nummer = np.arange(lagen)
    dx = (nummer / lagen)[:, None]
    dy = ((3 * nummer % lagen) / lagen)[:, None]
    basis = (nummer * breite * breite)[:, None] + (lauf * f)[None, :]          # (lagen, laeufe)

    def global_index(pos):
        x = pos[:, 0] * k
        y = pos[:, 1] * k
        ix = np.minimum((x + dx).astype(np.int64), k)                            # pos >= 0, darum nur die obere Grenze
        iy = np.minimum((y + dy).astype(np.int64), k)
        return basis + ix * breite + iy

    def q_werte(gi):
        return summe(W.take(gi, axis=0), 0)                                      # (laeufe, 4)

    episode = np.zeros(m, np.int64)
    dauer = np.zeros(m, np.int64)
    laengen = [[] for _ in range(m)]
    starts = welt.flaeche_start(e.seed, lauf[None, :], np.arange(BLOCK)[:, None])     # (Fahrt, Lauf, 2), nach Bedarf verlängert
    pos = starts[0].copy()
    gi = global_index(pos)
    nz, uc, za, ug = zufallsblock(e.seed, lauf, 0)
    a = waehle(q_werte(gi), uc[0], za[0], ug[0], e.eps)
    q_sarsa = e.verfahren == "sarsa"
    naechster = 0
    ende_t = max(pruefpunkte) if pruefpunkte else 0
    for t in range(min(schritte, ende_t)):
        i = t % BLOCK
        al = e.alpha / (1.0 + t / e.tau_alpha) if e.tau_alpha else e.alpha
        ep = e.eps / (1.0 + t / e.tau_eps) if e.tau_eps else e.eps
        neu, fertig, _ = welt.bewege(pos, a, nz[i])
        gi_neu = global_index(neu)
        q_neu = q_werte(gi_neu)
        j = (t + 1) % BLOCK
        if j == 0:
            nz, uc, za, ug = zufallsblock(e.seed, lauf, t + 1)
        a_neu = waehle(q_neu, uc[j], za[j], ug[j], ep)
        ziel = q_neu[lauf, a_neu] if q_sarsa else q_neu.max(axis=1)
        sa = gi * 4 + a                                       # in einem Lauf sind die lagen Stellen verschieden: += ist ohne Kollision
        q_alt = summe(flach.take(sa), 0)
        delta = -1.0 + np.where(fertig, 0.0, ziel) - q_alt
        flach[sa] += (al / lagen) * delta
        pos, gi, a = neu, gi_neu, a_neu
        dauer += 1
        ende = fertig | (dauer >= e.cap)
        if ende.any():
            ix = np.flatnonzero(ende)
            for n in ix:
                laengen[n].append(int(dauer[n]))
            dauer[ix] = 0
            episode[ix] += 1
            while episode[ix].max() >= len(starts):
                starts = np.concatenate([starts, welt.flaeche_start(e.seed, lauf[None, :], np.arange(len(starts), len(starts) + BLOCK)[:, None])])
            pos[ix] = starts[episode[ix], ix]
            gi[:, ix] = global_index(pos)[:, ix]
            a[ix] = waehle(q_werte(gi[:, ix]), uc[j][ix], za[j][ix], ug[j][ix], ep)
        if naechster < len(pruefpunkte) and t + 1 == pruefpunkte[naechster]:
            yield t + 1, W.reshape(m, f, 4).copy(), laengen
            laengen = [[] for _ in range(m)]
            naechster += 1
