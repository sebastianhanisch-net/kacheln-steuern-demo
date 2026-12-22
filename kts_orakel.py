"""Maßstab: die kürzeste erwartete Fahrt, auf einem feinen Gitter gerechnet (Wertiteration), dann simuliert. Kein Teil des Lernens.

Gitter mit n × n Knoten (nur freie: nicht im Regal, nicht im Ziel), Wert zwischen den Knoten bilinear über die freien Nachbarn, das Rauschen als
5 × 5 Mittelpunkte. V = 1 + min über die Aktionen von E[V am nächsten Ort] (Ziel 0). Danach gierig mit einem Schritt Vorausschau auf der stetigen
Fläche fahren. Ein Beweis der Optimalität ist das nicht: An Ziel und Regal interpoliert das Gitter über Kanten hinweg. Dazu die einfache Faustregel
„erst hoch, dann nach rechts“ als Obergrenze: Ein Gitterergebnis über ihr wäre falsch."""

import numpy as np

import kts_welt as welt

QUADRATUR = 5


def rauschpunkte(q: int = QUADRATUR) -> np.ndarray:
    u = ((np.arange(q) + 0.5) / q * 2.0 - 1.0) * welt.FLAECHE_RAUSCHEN
    return np.stack(np.meshgrid(u, u, indexing="ij"), axis=-1).reshape(-1, 2)


class Gitter:
    def __init__(self, n: int, q: int = QUADRATUR):
        self.n = n
        g = np.round(np.linspace(0.0, 1.0, n), 10)      # Knoten auf den Rändern der Rechtecke exakt treffen
        alle = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
        frei = ~(welt.im_regal(alle) | welt.im_ziel(alle))
        self.nr = -np.ones(n * n, np.int64)
        self.nr[frei] = np.arange(frei.sum())
        self.punkte = alle[frei]
        self.N = len(self.punkte)
        self.rausch = rauschpunkte(q)

    def interpoliere(self, pos: np.ndarray):
        """(Knoten (m, 4), Gewichte (m, 4)); Gewichte je Zeile Summe 1. Ohne gültigen Nachbarn: der nächste freie Knoten."""
        n = self.n
        fx, fy = pos[:, 0] * (n - 1), pos[:, 1] * (n - 1)
        ix, iy = np.minimum(fx.astype(np.int64), n - 2), np.minimum(fy.astype(np.int64), n - 2)
        tx, ty = fx - ix, fy - iy
        spalte = np.empty((len(pos), 4), np.int64)
        gew = np.empty((len(pos), 4))
        for k, (ox, oy) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            knoten = self.nr[(ix + ox) * n + (iy + oy)]
            g = (tx if ox else 1 - tx) * (ty if oy else 1 - ty)
            spalte[:, k] = np.maximum(knoten, 0)
            gew[:, k] = np.where(knoten >= 0, g + 1e-12, 0.0)
        s = gew.sum(axis=1, keepdims=True)
        leer = np.flatnonzero(s[:, 0] < 1e-9)
        for i in leer:
            j = int(((self.punkte - pos[i]) ** 2).sum(axis=1).argmin())
            spalte[i] = j
            gew[i] = 0.25
            s[i] = 1.0
        gew /= np.where(s > 0, s, 1.0)
        return spalte, gew

    def uebergaenge(self):
        """Je Aktion (Knoten (N, 4·q²), Gewichte (N, 4·q²)); Anteil, der im Ziel endet, hat Gewicht 0."""
        q2 = len(self.rausch)
        raus = []
        for a in range(4):
            start = np.repeat(self.punkte, q2, axis=0)
            neu, fertig, _ = welt.bewege(start, np.full(len(start), a), np.tile(self.rausch, (self.N, 1)))
            spalte, gew = self.interpoliere(neu)
            gew[fertig] = 0.0
            raus.append((spalte.reshape(self.N, -1), gew.reshape(self.N, -1) / q2))
        return raus

    def wertiteration(self, tol: float = 1e-9, max_it: int = 5000):
        """V = erwartete Restschritte je Knoten. Rückgabe (V, Durchgänge, größte letzte Änderung)."""
        P = self.uebergaenge()
        V = np.zeros(self.N)
        it, d = 0, np.inf
        for it in range(1, max_it + 1):
            neu = None
            for spalte, gew in P:
                q = np.einsum("ij,ij->i", gew, V.take(spalte))
                neu = q if neu is None else np.minimum(neu, q)
            neu += 1.0
            d = float(np.abs(neu - V).max())
            V = neu
            if d < tol:
                break
        return V, it, d

    def wert(self, V: np.ndarray, pos: np.ndarray) -> np.ndarray:
        spalte, gew = self.interpoliere(pos)
        return (V[spalte] * gew).sum(axis=1)

    def aktion(self, V: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Beste Aktion je Ort mit einem Schritt Vorausschau."""
        q2 = len(self.rausch)
        kosten = np.empty((len(pos), 4))
        start = np.repeat(pos, q2, axis=0)
        noise = np.tile(self.rausch, (len(pos), 1))
        for a in range(4):
            neu, fertig, _ = welt.bewege(start, np.full(len(start), a), noise)
            v = self.wert(V, neu)
            v[fertig] = 0.0
            kosten[:, a] = v.reshape(len(pos), q2).mean(axis=1)
        return kosten.argmin(axis=1)


def fahre_mit(politik, startpunkte: np.ndarray, seed: int, grenze: int = 400):
    """Fahrt mit einer Funktion Ort -> Aktion; Rauschen wie bei der Auswertung. Rückgabe (angekommen, schritte)."""
    pos = startpunkte.copy()
    m = len(pos)
    nr = np.arange(m)
    schritte = np.full(m, grenze)
    aktiv = nr.copy()
    for t in range(grenze):
        if len(aktiv) == 0:
            break
        p = pos[aktiv]
        neu, fertig, _ = welt.bewege(p, politik(p), welt.rauschen(seed, nr[aktiv], t))
        pos[aktiv] = neu
        schritte[aktiv[fertig]] = t + 1
        aktiv = aktiv[~fertig]
    an = np.ones(m, bool)
    an[aktiv] = False
    return an, schritte


def faustregel(pos: np.ndarray) -> np.ndarray:
    """Links am Regal vorbei nach oben (bis y = 0,92), dann nach rechts; am rechten Rand (x ab 0,9) wieder hoch."""
    x, y = pos[:, 0], pos[:, 1]
    return np.where(x >= welt.FLAECHE_ZIEL, 0, np.where((y < 0.92) & (x < 0.33), 0, 1))
