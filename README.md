# Steuern mit Näherung – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-kacheln-steuern-demo.streamlit.app/)**

Teil der Konzepte-Reihe **Lernen mit Merkmalen** („Funktionsapproximation“) der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Davor steht „Gierig ins Abseits“ (Bewerten und
Verbessern auf genäherten Werten), danach die Verfahrenswahl der Reihe. Neu ist hier: **beim Lernen wird gesteuert**, der Roboter wählt seine Züge aus den Werten, die er gerade erst lernt.

Vehikel: eine **stetige Lagerfläche**. Ein Roboter steht an einem Punkt $(x, y)$ im Einheitsquadrat, fährt in vier Richtungen (Schritt 0,05, Rauschen ±0,01), ein Regal in der Mitte weist ihn ab,
oben rechts liegt das Ziel, jeder Schritt kostet 1. Statt einer Tabelle lernt er mit **SARSA** (und zum Vergleich **Q-Learning**) Gewichte über **Kacheln**: 8 gegeneinander verschobene Raster zu je 8 × 8 Kacheln.

## Warum dieses Problem

In der Tabellenwelt gehört zum Lernen am Ende eine Politik, die man mitnimmt. Mit Merkmalen ist das nicht so einfach: Die Werte jedes Ortes teilen sich Gewichte mit Nachbarn, jede Aktualisierung
verschiebt sie mit. Die Kernfrage: **Ist die Politik, die man nach dem Lernen mitnimmt, die, die beim Lernen fuhr, und bleibt sie erhalten?**

## Befunde

Alle Zahlen: SARSA mit α = 0,5, ε = 0,1, 8 × 8 Kacheln (8 Raster), Startwerte 0, 100 000 Übergänge, 20 Läufe, Zufalls-Seed 1, wenn nichts anderes dabeisteht. „Gut“ und „verloren“ wie unter Methodik.

**In der Standardeinstellung ist eine gute Politik kein erreichter Zustand.** Alle 20 von 20 Läufen hatten an mindestens einem Prüfpunkt eine gute Politik, und alle 20 waren an einem späteren wieder nicht gut. Am Ende sind 17 gut.
Mit den Zufalls-Seeds 2 und 3 sind es am Ende 13 und 14, verloren haben 19 von 20 und 20 von 20.

* **Meist liegt es an nicht angekommenen Starts:** Ab 20 000 Übergängen scheitern 137 der 159 nicht guten Lauf-Prüfpunkte allein daran, dass ein Teil der Starts nicht ankommt (im Median 4 von 100, höchstens 49).
* **Die Fahrtlänge beim Lernen verrät es kaum:** Ab 20 000 Übergängen dauerte eine Fahrt beim Lernen (Median) an nicht guten Prüfpunkten 38 Schritte, an guten 37.
* **Ohne Erkundung gelernt (ε = 0)** sind am Ende 20, 19 und 18 von 20 Läufen gut (Zufalls-Seeds 1, 2, 3). Auch dort ging die gute Politik zwischenzeitlich verloren: 20, 20 und 17 von 20 Läufen
  (bei Prüfpunkten nur alle 10 000 Übergänge zählt man mit Zufalls-Seed 1 nur 11; die Zählung hängt am Abstand).

**Die Politik, die man ohne Erkundung mitnimmt, kann am Regal hängen bleiben.** Am Ende kommen gierig 13 von 2 000 Starts nicht an (Zufalls-Seeds 2 und 3: 38 und 25). In allen diesen Fahrten werden in
den letzten 100 Schritten mindestens 90 % der Züge am Regal abgewiesen, und der Roboter bewegt sich nicht: Er wählt am selben Ort wieder dieselbe Richtung. Mit ε = 0,05 beim Fahren kommen am Ende in dieser Auswertung
(Zufalls-Seed 1000) alle 2 000 Starts an (alle drei Lern-Seeds). Früher im Training reicht das nicht: Nach 20 000 Übergängen fehlen gierig 259 Starts, mit ε = 0,05 noch 40; nach 10 000 sind es 1 795 und 1 381.
Mit ε = 0 gelernt fehlen am Ende gierig 0, 1 und 2 Starts.

**Schrittweite** (SARSA; einmal gut / am Ende gut, von 20):

| α | 0,1 | 0,2 | 0,5 | 1,0 | 1,5 |
|---|---|---|---|---|---|
| einmal gut | 7 | 20 | 20 | 20 | 1 |
| am Ende gut | 3 | 9 | 17 | 2 | 0 |

Mit SARSA und α = 1,5 laufen die Gewichte davon: nach 40 000 Übergängen liegt in jedem der 20 Läufe ein Gewicht über 10⁹ (dort wird nicht weitergerechnet).

**Was beruhigt?** Zufalls-Seeds 1 / 2 / 3; Prozentwerte über die Lauf-Prüfpunkte im letzten Viertel (nach 75 000 Übergängen).

| Zeitplan | Politikwechsel | nicht gut | über 1,2 × Maßstab | am Ende gut (von 20) |
|---|---|---|---|---|
| α und ε fest | 22,8 / 22,8 / 23,5 % | 29 / 28 / 27 % | 23 / 15 / 19 % | 17 / 13 / 14 |
| α fällt | 10,5 / 11,1 / 10,4 % | 40 / 49 / 44 % | 26 / 29 / 27 % | 11 / 10 / 10 |
| α und ε fallen | 4,1 / 4,2 / 4,0 % | 12 / 10 / 17 % | 5 / 6 / 6 % | 16 / 18 / 16 |

Fallendes α allein ändert die Politik seltener, hat aber mehr schlechte Prüfpunkte. Fallendes α **und** ε senkt beides. „Fallend“ heißt: geteilt durch 1 + Übergang / 20 000. Eine andere Form
des Abfallens ist nicht gemessen. „Über 1,2 × Maßstab“ rechnet einen nicht angekommenen Start mit 400 Schritten in das Mittel ein, „nicht gut“ wertet ihn sofort.

Das Senken von α ist dafür nicht nötig: Fällt nur ε (α fest), ergeben die Zufalls-Seeds 1 / 2 / 3 Politikwechsel 12,7 / 13,4 / 12,6 %, nicht gut 13 / 8 / 2 % und am Ende gut 16 / 20 / 19 von 20, also
ebenfalls seltenere Wechsel und weniger schlechte Prüfpunkte als mit festen Werten. Diese Variante zeigt die App nicht (Messung dieser README, nicht im Test).

**SARSA oder Q-Learning?** (ε = 0,1, α = 0,5, je 3 Zufalls-Seeds zu 20 Läufen.) Am Ende gut: SARSA 44 von 60, Q-Learning 42 von 60, die Bereiche je Seed überlappen. Q-Learning wechselt im letzten
Viertel bei jedem der drei Seeds seltener die Richtung (15,6 bis 15,9 % gegen 22,8 bis 23,5 %) und hat weniger nicht gute Prüfpunkte (19 bis 26 % gegen 27 bis 29 %). Ob das über diese Fläche und
drei Seeds hinaus gilt, ist nicht gemessen.

**Maßstab.** Die Gitter-Lösung braucht auf den 100 Auswertungsstarts im Mittel 33,27 Schritte (101 × 101 und 201 × 201 Knoten gleich), auf 4 000 Starts 32,96. Ein Weg nach Faustregel (links bis nach oben
fahren, dann nach rechts, am rechten Rand hoch) braucht 33,87 bzw. 33,51: Die Aufgabe ist leicht, das Thema ist die Stabilität.

## Befunde und Korrekturen

Gegenüber einer früheren, kleineren Messung zur Planung dieser Demo (eigener Code) hat der Bau dieses geändert:

* Die hängenden Fahrten liegen nicht nur an der rechten Regalkante, sondern je nach Lauf an verschiedenen Seiten (mit Zufalls-Seed 1 rechts und unten).
* Auch mit fallendem α und ε liegen 5 bis 6 % der späten Lauf-Prüfpunkte über dem 1,2-Fachen des Maßstabs; erwartet waren keine.
* Fallendes α allein bringt mehr schlechte Prüfpunkte als festes α.
* Bei α = 1,0 sind am Ende 2 statt 3 Läufe gut.
* Mit α = 0,5 gibt es am Ende 13 bis 38 statt 13 bis 26 hängende Starts von 2 000.
* Die Politikwechsel (22,8 / 10,5 / 4,1 % mit Zufalls-Seed 1) weichen ab, vermutlich weil Prüfpunktabstand, Länge und Zahl der Läufe anders sind.

## Modell

* Zustand $s = (x, y) \in [0,1]^2$, vier Aktionen (hoch, rechts, runter, links), Belohnung −1 je Schritt, $\gamma = 1$, Ziel $x, y \ge 0{,}9$.
* Start gleichverteilt in $[0, 0{,}2)^2$. Ein Zug ins Regal $(0{,}35 < x < 0{,}65,\ 0{,}25 < y < 0{,}75)$ wird abgewiesen (der Roboter bleibt stehen), an der Wand wird geklemmt.
* Merkmale: 8 Lagen, Lage $k$ um $(k/8,\ 3k \bmod 8 / 8)$ Kachelbreiten verschoben; je Lage ist genau eine Kachel aktiv. Schätzung $\hat q(s,a)$ = Summe der aktiven Gewichte.
* Lernen: ein Übergang je Zeitschritt, Schrittweite $\alpha/8$ je aktivem Gewicht, ε-gierige Wahl mit zufälligem Gleichstandsbruch, Fahrten werden nach 1 000 Schritten abgebrochen (mit Weiterschätzen).
* Auswertung: gierig (oder mit ε = 0,05), Gleichstand an die erste Richtung, 100 feste Starts, gleiche Rauschwürfe für alle Läufe, Abbruch nach 400 Schritten.

Die Formeln mit Lesehilfe stehen im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

* **Prüfpunkte:** alle 5 000 Übergänge (20 Prüfpunkte bis 100 000). An jedem wird gierig gefahren und mit dem Maßstab verglichen.
* **„Gut“:** alle 100 Starts kommen an und brauchen im Mittel höchstens das 1,2-Fache des Maßstabs.
* **„Verloren“:** ein Lauf, der an einem Prüfpunkt gut war und an einem späteren nicht. Die Zählung hängt am Abstand der Prüfpunkte.
* **Maßstab:** Wertiteration auf einem Gitter mit 201 × 201 Knoten (bilinear, Rauschen als 5 × 5 Punkte), dann gierig mit einem Schritt Vorausschau gefahren. **Kein Beweis der Optimalität.**
* **Zufall:** ausschließlich SplitMix64. Lern-Zufalls-Seed 1 (bei Wiederholungen 2 und 3) mit 20 Läufen; Auswertung Zufalls-Seed 1000.
* **Vorgerechnet:** 22 Einstellungen in `kts_daten.json`, Gewichte für „mit“ und „ohne Erkundung gelernt“ an 6 Trainingsständen in `kts_gewichte.json` (float32). Die Messreihen werden auf genau den gespeicherten float32-Gewichten gemessen.

## Ehrliche Grenzen

* Eine Fläche, ein Regal, eine Schrittlänge: Die Zählungen gelten für diese Aufgabe, nicht für „Steuern mit Näherung“ allgemein.
* Die Aufgabe ist zum Ankommen leicht: Mit Kacheln so groß wie die ganze Fläche (8 Raster) sind am Ende 18 von 20 Läufen gut, mit 16 × 16 Kacheln nur 5 (jeweils Zufalls-Seed 1). Das Thema ist die Stabilität der Politik, nicht, ob sie lernbar ist.
* Mit Startwert −100 statt 0 sind am Ende 10 statt 17 von 20 Läufen gut.
* Höchstens 3 Lern-Seeds zu je 20 Läufen; Schrittweite, Kacheln und Startwert sind nur mit Zufalls-Seed 1 gerechnet. Die Zählungen streuen mit dem Seed (am Ende gut: 17, 13, 14 von 20).
* Der Maßstab ist eine Gitter-Näherung; an Ziel und Regal interpoliert sie über Kanten hinweg.
* Was nach 100 000 Übergängen geschieht, ist nicht gemessen.
* **Ein Beweis, dass lineares Q-Learning mit ε-gierigem Verhalten hier beschränkt bleiben muss, ist uns nicht bekannt.** In den SARSA-Läufen mit α bis 1,0 und den Q-Learning-Läufen mit α = 0,5 ist nichts davongelaufen (größtes Gewicht im Betrag unter 21).
  Die Ergebnisse zur Beschränktheit, die wir kennen (Meyn 2024; Liu, Xie, Zhang 2025), setzen eine weiche Erkundung (ε-Softmax mit angepasster Temperatur) und γ < 1 voraus; hier ist die Erkundung hart ε-gierig und γ = 1.

## Abgrenzung

`q-learning-demo` und `sarsa-demo` rechnen dieselben Regeln mit einer Tabelle auf einem Gitter; `dqn-demo` nimmt ein kleines Netz. Hier ist alles linear, die Merkmale sind von Hand gewählt
(Kacheln), und die Frage ist die Politik, die man danach mitnimmt. Wann Schätzwerte unter linearer Näherung davonlaufen, zeigt die Demo „Drei Zutaten“ der Reihe.

## Literatur

* R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018: Abschnitt 9.5 (Kachelkodierung), Kapitel 10 (Steuern mit Näherung; nur die Stellen zum Pendeln), in einer Textfassung gelesen.
* X. Liu, Z. Xie, S. Zhang 2025: *Linear Q-Learning Does Not Diverge in L²: Convergence Rates to a Bounded Set*, arXiv:2501.19254 (Kurzfassung und Teile der HTML-Fassung gelesen).
* S. Meyn 2024: *The Projected Bellman Equation in Reinforcement Learning*, IEEE Transactions on Automatic Control (nicht selbst gelesen; Voraussetzungen nach der Wiedergabe bei Liu, Xie, Zhang).

## Tests

102 Tests: Handrechnung eines Lernschritts; ein **Orakel**, das die schnelle Lernschleife (alle Läufe zugleich) bitgleich gegen eine einfache Schleife über einen Lauf mit dichten
Merkmalsvektoren rechnet, die Auswertungsfahrt gegen eine Schritt-für-Schritt-Fahrt und den Maßstab gegen Simulation und Faustregel; Randfälle; die vorgerechneten Dateien (erster Prüfpunkt von
vier Einstellungen neu gerechnet, alle gespeicherten Fahrten nachgefahren); Verdikte, Presets, Layout, App; die Messzahlen dieser README (außer der Laufzeit, den Werten der früheren Planungsmessung und den als „nicht im Test“ gekennzeichneten). Den vollen Vergleich aller Messreihen macht
`python tools/erzeuge_daten.py --check`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `kts_welt.py` | Lagerfläche, Regal, Start, Merkmale (Auszug aus dem gemeinsamen Messkern der Reihe) |
| `kts_rng.py` | SplitMix64 (wortgleiche Kopie des Messkerns) |
| `kts_lernen.py` | SARSA und Q-Learning, alle Läufe zugleich |
| `kts_auswerten.py` | gierige Fahrt, „gut“, hängende Starts, Politikwechsel |
| `kts_orakel.py` | Maßstab (Wertiteration auf dem Gitter) und Faustregelweg |
| `kts_messung.py` | die vorgerechneten Einstellungen und was je Prüfpunkt festgehalten wird |
| `kts_daten.py`, `kts_daten.json`, `kts_gewichte.json` | Lesen/Schreiben und die Messreihen |
| `tools/erzeuge_daten.py` | Erzeuger mit `--check` |
| `kts_evaluation.py` | Kennzahlen und Verdikte (reine Funktionen) |
| `kts_visualization.py`, `kts_pdf_export.py` | Abbildungen, PDF-Bericht |
| `kts_constants.py`, `kts_presets.py`, `kts_layout.py`, `modul_frisch.py` | Regler, Permalink, Presets, fester Kopf, Neuladen nach Updates |
| `tests/` | Kern, Orakel, Daten, Verdikte, Presets, App, Layout, Behauptungen dieser README |

## Bewusst nicht enthalten

* Keine Netze, keine Zielnetze, kein Replay (andere Demos der Reihe bzw. `dqn-demo`).
* Keine Eligibility-Spuren, kein erwartetes SARSA, keine Merkmalsauswahl (nur Kacheln).
* Keine weitere Fläche (Trennwand, mehrere Regale).
* Kein Nachweis, ob ein Verfahren konvergiert; nur Messungen über 100 000 Übergänge.

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py --server.port 9716
```

Die Streamlit-Cloud läuft mit Python 3.12. Messreihen neu rechnen: `python tools/erzeuge_daten.py` (rund 25 Minuten auf einem Arbeitsplatzrechner, ein Thread), prüfen: `python tools/erzeuge_daten.py --check`.

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
