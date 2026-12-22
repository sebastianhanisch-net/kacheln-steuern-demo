"""Konstanten: Regler-Werte, Namen, Farben und Presets."""

STAENDE = (5_000, 10_000, 20_000, 40_000, 70_000, 100_000)   # gleich kts_messung.STAENDE (Test)
LAEUFE = 20
DEFAULT_LAUF = 1
DEFAULT_STAND = 100_000

# Erkundung beim Lernen: Schlüssel -> Messreihe
LERNEN = ("mit", "ohne")
LERNEN_NAMEN = {"mit": "ε = 0,1 (erkundet)", "ohne": "ε = 0 (nur gierig)"}
LERNEN_REIHE = {"mit": "basis", "ohne": "eps0"}

# Erkundung beim Fahren (Auswerten)
FAHREN = ("aus", "an")
FAHREN_NAMEN = {"aus": "aus (ε = 0)", "an": "an (ε = 0,05)"}
FAHREN_EPS = {"aus": 0.0, "an": 0.05}

# Experiment 2: Schrittweite
ALPHA = ("0.1", "0.2", "0.5", "1.0", "1.5")
ALPHA_NAMEN = {"0.1": "α = 0,1", "0.2": "α = 0,2", "0.5": "α = 0,5 (Standard)", "1.0": "α = 1,0", "1.5": "α = 1,5"}
ALPHA_REIHE = {"0.1": "a01", "0.2": "a02", "0.5": "basis", "1.0": "a10", "1.5": "a15"}

# Experiment 3: Zeitplan von Schritt und Erkundung
PLAN = ("fest", "a", "ae")
PLAN_NAMEN = {"fest": "α und ε fest", "a": "α fällt", "ae": "α und ε fallen"}
PLAN_REIHE = {"fest": "basis", "a": "a_faellt", "ae": "ae_faellt"}

# Experiment 4: Verfahren
VERFAHREN = ("sarsa", "q")
VERFAHREN_NAMEN = {"sarsa": "SARSA", "q": "Q-Learning"}
VERFAHREN_REIHE = {"sarsa": "basis", "q": "q"}

SEEDS_WIEDERHOLT = ("", "_s2", "_s3")          # Zufalls-Seeds 1, 2, 3 (Reihenname + Anhang)

# Farben
FARBE_AN = "rgba(46,107,101,0.28)"            # Fahrten, die ankommen
FARBE_HAENGT = "#c0392b"                      # Fahrten, die nicht ankommen
FARBE_REGAL = "rgba(90,90,90,0.55)"
FARBE_ZIEL = "rgba(46,160,67,0.30)"
FARBE_START = "rgba(31,119,180,0.14)"
FARBE_PLAN = {"fest": "#c0392b", "a": "#e08a1e", "ae": "#2F6B65"}
FARBE_VERFAHREN = {"sarsa": "#2F6B65", "q": "#7b4fa1"}
FARBE_LERNEN = "#4c78a8"
FARBE_GIERIG = "#c0392b"

PRESETS = {
    "Gierig nach 100 000 Übergängen": {},
    "Erkundung beim Fahren an": {"fahren": "an"},
    "Ohne Erkundung gelernt": {"lernen": "ohne"},
    "Früher Stand: 10 000 Übergänge": {"stand": 10_000},
    "Schritt und Erkundung fallen": {"plan": "ae"},
    "Großer Schritt: α = 1,5": {"alpha": "1.5"},
}
PRESET_HELP = {
    "Gierig nach 100 000 Übergängen": "Der Standardfall: mit Erkundung gelernt (α = 0,5, ε = 0,1), danach ohne Erkundung gefahren.",
    "Erkundung beim Fahren an": "Dieselben Gewichte, aber beim Fahren wird mit ε = 0,05 gelegentlich eine zufällige Richtung gewählt.",
    "Ohne Erkundung gelernt": "Beim Lernen fuhr die gierige Politik selbst (ε = 0, Startwerte 0); auch ausgewertet wird sie ohne Erkundung.",
    "Früher Stand: 10 000 Übergänge": "Die Gewichte nach einem Zehntel der Übergänge: viele Starts kommen gierig noch nicht an.",
    "Schritt und Erkundung fallen": "Experiment 3 zeigt den Zeitplan, bei dem Schrittweite und Erkundung mit der Zeit kleiner werden.",
    "Großer Schritt: α = 1,5": "Experiment 2 zeigt den Fall, in dem die Gewichte davonlaufen.",
}
