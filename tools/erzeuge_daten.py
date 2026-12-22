"""Erzeugt kts_daten.json und kts_gewichte.json (rund 25 Minuten auf einem Rechner) oder prüft sie mit --check.

    python tools/erzeuge_daten.py              # neu rechnen und schreiben
    python tools/erzeuge_daten.py --check      # neu rechnen und mit den Dateien vergleichen (Kennzahlen und Gewichte bitgleich)
    python tools/erzeuge_daten.py --check --nur basis,eps0    # nur einzelne Einstellungen
    python tools/erzeuge_daten.py --zwischen ORDNER           # Zwischenergebnisse je Einstellung ablegen und nach einem Abbruch wiederverwenden

Die Lernläufe benutzen nur Grundrechenarten und SplitMix64, die Ergebnisse müssen also bitgleich sein. Der Maßstab (Gitter-Lösung) summiert viele Werte,
dort gilt beim Vergleich eine Toleranz von 1e-6."""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

import kts_auswerten as aus  # noqa: E402
import kts_daten as D  # noqa: E402
import kts_messung as M  # noqa: E402
import kts_orakel as orakel  # noqa: E402
import kts_rng as fa_rng  # noqa: E402
import kts_welt as welt  # noqa: E402

GITTER = (101, 201)
ORAKEL_STARTS = 4000


def massstab_rechnen() -> dict:
    erg = {}
    starts = aus.startpunkte()
    viele = welt.flaeche_start(aus.SEED_FAHRT, 0, np.arange(ORAKEL_STARTS))
    for n in GITTER:
        G = orakel.Gitter(n)
        V, durch, rest = G.wertiteration()
        an, s = orakel.fahre_mit(lambda p, G=G, V=V: G.aktion(V, p), starts, aus.SEED_FAHRT)
        erg[f"gitter{n}"] = {"knoten": int(G.N), "durchgaenge": int(durch), "rest": float(rest), "angekommen_100": int(an.sum()), "mittel_100": float(s[an].mean()),
                              "gitterwert_start": float(G.wert(V, viele).mean())}
        if n == max(GITTER):
            an4, s4 = orakel.fahre_mit(lambda p, G=G, V=V: G.aktion(V, p), viele, aus.SEED_FAHRT)
            erg["simulation_4000"] = {"angekommen": int(an4.sum()), "mittel": float(s4[an4].mean())}
    for name, pkt in (("100", starts), ("4000", viele)):
        an, s = orakel.fahre_mit(orakel.faustregel, pkt, aus.SEED_FAHRT)
        erg[f"faustregel_{name}"] = {"angekommen": int(an.sum()), "mittel": float(s[an].mean())}
    erg["massstab"] = erg[f"gitter{max(GITTER)}"]["mittel_100"]
    return erg


def vergleiche(alt, neu, pfad: str, fehler: list, toleranz: float = 0.0):
    if isinstance(alt, dict):
        if set(alt) != set(neu):
            fehler.append(f"{pfad}: andere Schlüssel")
            return
        for k in alt:
            vergleiche(alt[k], neu[k], f"{pfad}.{k}", fehler, toleranz)
    elif isinstance(alt, list):
        if len(alt) != len(neu):
            fehler.append(f"{pfad}: andere Länge")
            return
        for i, (a, b) in enumerate(zip(alt, neu)):
            vergleiche(a, b, f"{pfad}[{i}]", fehler, toleranz)
    elif isinstance(alt, float) or isinstance(neu, float):
        if alt is None or neu is None or abs(alt - neu) > toleranz:
            fehler.append(f"{pfad}: {alt} statt {neu}")
    elif alt != neu:
        fehler.append(f"{pfad}: {alt} statt {neu}")


def zwischen(ordner, name, rechne):
    if ordner is None:
        return rechne()
    ordner.mkdir(parents=True, exist_ok=True)
    datei = ordner / f"{name}.pkl"
    if datei.exists():
        return pickle.loads(datei.read_bytes())
    erg = rechne()
    datei.write_bytes(pickle.dumps(erg))
    return erg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--nur", help="Kommaliste der Einstellungen (nur mit --check)")
    p.add_argument("--zwischen", type=Path, help="Ordner für Zwischenergebnisse (nur beim Erzeugen; gilt nur bei unverändertem Code)")
    args = p.parse_args()
    namen = list(M.EINSTELLUNGEN)
    if args.nur:
        if not args.check:
            p.error("--nur gibt es nur mit --check")
        namen = args.nur.split(",")
        unbekannt = [n for n in namen if n not in M.EINSTELLUNGEN]
        if unbekannt:
            p.error(f"unbekannt: {unbekannt}")
    fehler: list = []
    t0 = time.time()
    if args.check:
        alt = D.daten()
        print("Maßstab wird neu gerechnet …", flush=True)
        vergleiche(alt["massstab"], massstab_rechnen(), "massstab", fehler, toleranz=1e-6)
        massstab = alt["massstab"]["massstab"]
    else:
        print("Maßstab …", flush=True)
        erg_massstab = zwischen(args.zwischen, "massstab", massstab_rechnen)
        massstab = erg_massstab["massstab"]
        print(f"  Maßstab {massstab:.4f} Schritte ({time.time() - t0:.0f} s)", flush=True)
    reihen, bloecke, form = {}, {}, None
    for name in namen:
        t1 = time.time()
        zeilen, gew = M.messe(name, massstab) if args.check else zwischen(args.zwischen, name, lambda: M.messe(name, massstab))
        reihen[name] = zeilen
        if gew:
            bloecke[name] = {str(t): D.packe(W) for t, W in gew.items()}
            form = list(next(iter(gew.values())).shape)
        print(f"{name:12s} am Ende gut {sum(zeilen['gut'][-1]):2d}/20, angekommen {sum(zeilen['an'][-1]):4d}/2000, "
              f"max|w| {max(zeilen['max_w'][-1]):.3g}{'' if not zeilen['abgebrochen_bei'] else ' (davongelaufen, Halt bei ' + str(zeilen['abgebrochen_bei']) + ')'}  ({time.time() - t1:.0f} s)", flush=True)
        if args.check:
            vergleiche(alt["reihen"][name], zeilen, name, fehler)
            if gew:
                for t, W in gew.items():
                    if not np.array_equal(D.gewichte(name, t), W.astype(np.float64)):
                        fehler.append(f"Gewichte {name} {t} weichen ab")
    if args.check:
        print(f"GESAMT: {len(namen)} Einstellungen geprüft, {len(fehler)} Abweichungen")
        for f in fehler[:30]:
            print("  " + f)
        sys.exit(1 if fehler else 0)
    D.DATEI_DATEN.write_text(json.dumps({"massstab": erg_massstab, "reihen": reihen}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    D.DATEI_GEWICHTE.write_text(json.dumps({"form": form, "bloecke": bloecke}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"geschrieben in {time.time() - t0:.0f} s: {D.DATEI_DATEN.stat().st_size / 1e6:.2f} MB und {D.DATEI_GEWICHTE.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
