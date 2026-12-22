"""Steuern mit Näherung – interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

SARSA und Q-Learning auf einer stetigen Lagerfläche mit Kachelmerkmalen. Was nimmt man nach dem Lernen mit: die Politik, die beim Lernen fuhr, oder die
gierige? Die Messreihen (20 Läufe je Einstellung) sind vorgerechnet (`kts_daten.json`, `kts_gewichte.json`, Erzeuger `tools/erzeuge_daten.py`); live
gerechnet wird nur die Fahrt mit den gespeicherten Gewichten eines Laufs.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import kts_auswerten as aus
import kts_constants as C
import kts_daten as D
import kts_evaluation as ev
from kts_evaluation import ganz, komma, prozent
from kts_layout import dunkles_design, kopf_css
from kts_pdf_export import bericht
from kts_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    sidebar_presets,
    sync_query_params,
    zufaelliger_lauf,
)
from kts_visualization import figur_beruhigung, figur_kacheln, figur_politik, figur_spuren, figur_verfahren, figur_verlauf

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Steuern mit Näherung – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _fahrt(reihe, stand, lauf, eps):
    """Die Fahrt eines Laufs mit den gespeicherten Gewichten (Rechnung in Sekundenbruchteilen)."""
    W = D.gewichte(reihe, stand)[lauf - 1:lauf]
    erg = aus.fahre(W, 8, 8, eps=eps, laeufe_nr=[lauf - 1], spur=True)
    k = aus.kennzahlen(erg["angekommen"], erg["schritte"], ev.massstab())
    return erg, {"angekommen": int(k["angekommen"][0]), "mittel": float(k["mittel"][0]), "gut": bool(k["gut"][0])}


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in kts_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Steuern mit Näherung")

basis_kz = ev.kennzahlen(ev.reihe("basis"))
basis_vgl = ev.pruefpunkt_vergleich(ev.reihe("basis"), ev.massstab())
st.markdown(
    f"""
Ein Roboter fährt auf einer **Lagerfläche ohne Felder**: Sein Ort ist ein Punkt, das Ziel liegt oben rechts, in der Mitte steht ein Regal. Weil es unendlich viele Orte gibt, merkt er sich
keine Tabelle, sondern **Gewichte über Kacheln**, und lernt mit SARSA, wie man am schnellsten ankommt. Die Frage dieser Demo: **Was nimmt man danach mit?** Im Standardfall sind
nach 100 000 Übergängen {basis_kz['ende_gut']} von {C.LAEUFE} Läufen gut, aber {basis_kz['verloren']} von {basis_kz['je_gut']} Läufen, die einmal gut waren, waren an einem späteren
Prüfpunkt wieder nicht gut. {basis_vgl['nur_haenger']} der {basis_vgl['nicht_gut']} nicht guten Lauf-Prüfpunkte ab {ganz(ev.AB_UEBERGANG)} Übergängen
scheitern allein daran, dass ein Teil der Starts nicht ankommt (im Median {ganz(basis_vgl['fehlt_median'])} von {aus.STARTS}, höchstens {basis_vgl['fehlt_max']}). Eine Politik, die man ohne die Erkundung fährt, mit der sie gelernt wurde, kann am Regal hängen bleiben.
Weiter unten: **Ergebnis**, vier **Experimente**, **Wo die Annahmen enden** und die Formeln.
"""
)

with st.expander("So funktioniert Steuern mit Näherung", expanded=True):
    links, rechts = st.columns([3, 2])
    with links:
        st.markdown(
            """
1. **Merkmale:** Über der Fläche liegen **8 gegeneinander verschobene Raster** aus Kacheln (Lagen). Jeder Ort liegt in genau einer Kachel je Raster, also sind für ihn genau
   8 Kacheln aktiv. Diese Ja/Nein-Angaben sind seine **Merkmale**. Nahe Orte teilen sich viele aktive Kacheln, ferne keine.
2. **Gewichte:** Für jede Kachel und jede der vier Richtungen (hoch, rechts, runter, links) lernt der Roboter eine Zahl, ein **Gewicht**. Die Schätzung *q(Ort, Richtung)* ist
   die Summe der 8 aktiven Gewichte: wie viele Schritte (mit Minuszeichen) noch bis zum Ziel, wenn er jetzt diese Richtung fährt.
3. **SARSA:** Er fährt meist die Richtung mit der größten Schätzung, mit Wahrscheinlichkeit ε = 0,1 eine zufällige (**Erkundung**). Nach jedem Schritt vergleicht er die
   Schätzung mit „−1 + Schätzung am neuen Ort für die nächste Richtung“; die Differenz heißt δ, und jedes aktive Gewicht bekommt α/8 · δ.
4. **Mitnehmen:** Am Ende behält man die Gewichte und fährt **gierig**: immer die größte Schätzung, keine Zufälle mehr. Beim Lernen dagegen wurde nach jedem Schritt nachgestellt (und mit ε = 0,1 gelegentlich gewürfelt).
"""
        )
    with rechts:
        st.plotly_chart(figur_kacheln(0.42, 0.18), width="stretch", key="bild_kacheln")
        st.caption("Zwei der acht Raster (durchgezogen und gepunktet) und die beiden aktiven Kacheln am Punkt.")
    st.markdown(
        "**Ein Schritt von Hand** (nur 2 Raster, α = ½, Gewichte und nächste Schätzung 0, Schritt kostet −1): δ = −1 + 0 − 0 = −1. Jedes der zwei aktiven Gewichte bekommt "
        "α/2 · δ = −¼, die Schätzung rückt also von 0 auf **−½**, das ist genau α · δ. Für den Ort selbst ändert die Rasterzahl nichts an diesem Schritt; "
        "sie bestimmt aber, wie fein Orte unterschieden werden und wie weit Nachbarn mitlernen."
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Die Fahrt** (Ergebnis und Experiment 1)")
    lauf = st.slider("Lauf", 1, C.LAEUFE, key="lauf_slider",
                     help=f"{C.LAEUFE} Läufe desselben Trainings mit dem Zufalls-Seed 1: jeder Lauf würfelt Start, Rauschen und Erkundung anders.")
    st.button("🎲 Anderen Lauf zeigen", width="stretch", on_click=zufaelliger_lauf)
    stand = st.select_slider("Trainingsstand (Übergänge)", options=C.STAENDE, key="stand_slider", format_func=ganz,
                             help="Wie viele Übergänge (Schritte mit Lernen) der Roboter gemacht hat, als die Gewichte festgehalten wurden.")
    lernen = st.radio("Erkundung beim Lernen", C.LERNEN, key="lernen_wahl", format_func=C.LERNEN_NAMEN.get,
                      help="Mit ε = 0 fuhr beim Lernen die gierige Politik selbst. Andere Richtungen kommen trotzdem dran, unter anderem weil eine gefahrene Richtung anfangs durch die Schrittkosten an Wert verliert (und bei Gleichstand durch Zufall).")
    fahren = st.radio("Erkundung beim Fahren", C.FAHREN, key="fahren_wahl", format_func=C.FAHREN_NAMEN.get,
                      help="Aus: die mitgenommene gierige Politik. An: mit ε = 0,05 wird gelegentlich eine zufällige Richtung gefahren.")
    st.markdown("**Experiment 2**")
    alpha = st.selectbox("Schrittweite α", C.ALPHA, key="alpha_wahl", format_func=C.ALPHA_NAMEN.get,
                         help="Die Schätzung rückt je Übergang um α · δ; je aktivem Gewicht α/8 · δ.")
    st.markdown("**Experiment 3**")
    plan = st.radio("Zeitplan", C.PLAN, key="plan_wahl", format_func=C.PLAN_NAMEN.get,
                    help="Fallend heißt: durch (1 + Übergang/20 000) geteilt, nach 100 000 Übergängen also ein Sechstel des Anfangswerts.")
    st.markdown("**Experiment 4**")
    verfahren = st.radio("Verfahren", C.VERFAHREN, key="verfahren_wahl", format_func=C.VERFAHREN_NAMEN.get,
                         help="Die beiden unterscheiden sich nur im Ziel: SARSA nimmt die Schätzung der nächsten Richtung, Q-Learning die größte.")

sync_query_params({"lauf_slider": int(lauf), "stand_slider": int(stand), "lernen_wahl": lernen, "fahren_wahl": fahren,
                   "alpha_wahl": alpha, "plan_wahl": plan, "verfahren_wahl": verfahren})

reihe_lernen = C.LERNEN_REIHE[lernen]
eps_fahren = C.FAHREN_EPS[fahren]
erg, k = _fahrt(reihe_lernen, int(stand), int(lauf), eps_fahren)
mass = ev.massstab()
gesamt = ev.stand_zahlen(reihe_lernen, int(stand), eps_fahren > 0)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3 = st.columns(3)
m1.metric("Starts, die ankommen", f"{k['angekommen']} von {aus.STARTS}", delta=f"{gesamt['vollstaendig']} von {C.LAEUFE} Läufen: alle an", delta_color="off")
mittel_text = komma(k["mittel"]) if k["angekommen"] else "–"
delta_text, delta_farbe = ev.delta_schritte(k["angekommen"], k["mittel"], mass)
m2.metric("Schritte im Mittel (angekommene Starts)", mittel_text, delta=delta_text, delta_color=delta_farbe)
m3.metric("Maßstab (Gitter-Lösung)", komma(mass, 2), delta=f"Schritte, Mittel über alle {aus.STARTS} Starts", delta_color="off")

links, rechts = st.columns(2)
with links:
    st.markdown(f"**Gelernte Richtung je Ort** (Lauf {lauf}, {ganz(stand)} Übergänge)")
    st.plotly_chart(figur_politik(D.gewichte(reihe_lernen, int(stand))[int(lauf) - 1], 8, 8), width="stretch", key="bild_politik")
with rechts:
    st.markdown(f"**Fahrspuren von {aus.STARTS} Starts** ({C.FAHREN_NAMEN[fahren]})")
    st.plotly_chart(figur_spuren(erg), width="stretch", key="bild_spuren")
st.caption(
    "Grün: Fahrten, die im Ziel enden; rot mit ✕: Fahrten, die nach 400 Schritten noch nicht da sind. Alle Läufe starten von denselben 100 Punkten im Quadrat unten links und "
    "bekommen dieselben Rauschwürfe. Der Maßstab ist die Wertiteration auf einem Gitter, keine bewiesene kürzeste Zeit."
)

if st.button("📄 PDF-Bericht erstellen"):
    st.session_state["pdf"] = (
        (reihe_lernen, int(stand), int(lauf), eps_fahren),
        bericht(
            [f"Lauf {lauf} von {C.LAEUFE} (Zufalls-Seed 1), Trainingsstand {ganz(stand)} Übergänge, Erkundung beim Lernen: {C.LERNEN_NAMEN[lernen]}, "
             f"Erkundung beim Fahren: {C.FAHREN_NAMEN[fahren]}"],
            [("Starts, die ankommen", f"{k['angekommen']} von {aus.STARTS}"), ("Schritte im Mittel (angekommene Starts)", mittel_text), ("Maßstab (Gitter-Lösung)", komma(mass, 2))],
            [ev.verdict_fahrt(k["angekommen"], k["mittel"], mass, gesamt, eps_fahren > 0)[1], ev.verdict_bleiben(ev.kennzahlen(ev.reihe(reihe_lernen)))[1]],
        ),
    )
pdf = st.session_state.get("pdf")
if pdf and pdf[0] == (reihe_lernen, int(stand), int(lauf), eps_fahren):
    st.download_button("PDF herunterladen", data=pdf[1], file_name="steuern-mit-naeherung.pdf", mime="application/pdf")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Was nimmt man mit, die gelernte oder die gefahrene Politik?")
kind, text = ev.verdict_fahrt(k["angekommen"], k["mittel"], mass, gesamt, eps_fahren > 0)
getattr(st, kind)(text)
kz_lernen = ev.kennzahlen(ev.reihe(reihe_lernen))
vgl = ev.pruefpunkt_vergleich(ev.reihe(reihe_lernen), mass)
kind, text = ev.verdict_bleiben(kz_lernen)
getattr(st, kind)(f"Über das ganze Training ({C.LERNEN_NAMEN[lernen]}, α = 0,5, 20 Prüfpunkte alle 5 000 Übergänge): {text}")
st.caption(
    f"„Gut“ heißt: alle {aus.STARTS} Starts kommen an und brauchen im Mittel höchstens das 1,2-Fache des Maßstabs ({komma(1.2 * mass)} Schritte). "
    f"Die Fahrtlänge beim Lernen verrät das kaum: Ab {ganz(ev.AB_UEBERGANG)} Übergängen dauerten sie (Median) an nicht guten Prüfpunkten {ganz(vgl['lern_nicht_gut'])} Schritte, "
    f"an guten {ganz(vgl['lern_gut'])}. {vgl['nur_haenger']} der {vgl['nicht_gut']} nicht guten Lauf-Prüfpunkte scheitern allein an nicht angekommenen Starts."
)

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Was fährt, wenn man das Erkunden abschaltet?")
st.caption(
    f"Alle {C.LAEUFE} Läufe am Trainingsstand {ganz(stand)}, je 100 Starts, vorgerechnet. Der Schalter „Erkundung beim Fahren“ ändert oben die Fahrspuren; die Tabelle zeigt beide."
)
zeilen = []
for schluessel in C.LERNEN:
    for eps_an in (False, True):
        g = ev.stand_zahlen(C.LERNEN_REIHE[schluessel], int(stand), eps_an)
        zeilen.append({
            "beim Lernen": C.LERNEN_NAMEN[schluessel],
            "beim Fahren": C.FAHREN_NAMEN["an" if eps_an else "aus"],
            f"Starts ohne Ankunft (von {ganz(C.LAEUFE * aus.STARTS)})": ganz(g["nicht"]),
            "Läufe mit allen 100": f"{g['vollstaendig']} von {C.LAEUFE}",
            "davon gut": f"{g['gut']} von {C.LAEUFE}",
        })
st.table(zeilen)
st.markdown(ev.text_haenger(ev.haengefaelle(reihe_lernen), ev.haenger_fahrt(erg), C.LERNEN_NAMEN[lernen]))

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Bleibt eine gute Politik?")
st.caption(f"SARSA, mit ε = 0,1 gelernt, Schrittweite wie links gewählt, Lauf {lauf}. Prüfpunkte alle 5 000 Übergänge; gefahren wird dort gierig. Vorgerechnet.")
reihe_alpha = C.ALPHA_REIHE[alpha]
st.plotly_chart(figur_verlauf(ev.reihe(reihe_alpha), int(lauf), mass), width="stretch", key="bild_verlauf")
st.caption("Oben offene Kreise: an diesem Prüfpunkt kommen nicht alle 100 Starts an (die Linie zeigt dann das Mittel der angekommenen; ohne Ankunft steht sie bei 400).")
kind, text = ev.verdict_bleiben(ev.kennzahlen(ev.reihe(reihe_alpha)))
getattr(st, kind)(f"{C.ALPHA_NAMEN[alpha]}: {text}")
alpha_zeilen = []
for a in C.ALPHA:
    kz = ev.kennzahlen(ev.reihe(C.ALPHA_REIHE[a]))
    alpha_zeilen.append({"α": C.ALPHA_NAMEN[a].replace("α = ", ""), "einmal gut (von 20)": kz["je_gut"], "danach verloren": kz["verloren"], "am Ende gut": kz["ende_gut"],
                         "größtes Gewicht am letzten Prüfpunkt (Betrag)": "über 10⁹, abgebrochen" if kz["davon"] else komma(kz["max_w"])})
st.table(alpha_zeilen)

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Was beruhigt?")
st.caption(
    "Festes α und ε gegen fallende Werte (SARSA, 8 × 8 Kacheln, 20 Läufe). „Politikwechsel“: Anteil der Punkte eines 30 × 30-Gitters, an denen sich die gierige Richtung seit dem "
    "letzten Prüfpunkt geändert hat. Ein Wechsel allein sagt noch nicht, ob die neue Richtung schlechter ist; das zeigt erst die Fahrt (rechts)."
)
plan_reihen = {p: ev.reihe(C.PLAN_REIHE[p]) for p in C.PLAN}
st.plotly_chart(figur_beruhigung(plan_reihen, plan), width="stretch", key="bild_beruhigung")
kz_plan = {p: ev.kennzahlen(z) for p, z in plan_reihen.items()}
kind, text = ev.verdict_beruhigung(plan, kz_plan[plan], kz_plan["fest"])
getattr(st, kind)(f"{C.PLAN_NAMEN[plan]}: {text}")
plan_zeilen = []
for p in C.PLAN:
    s = ev.summen(C.PLAN_REIHE[p])
    plan_zeilen.append({"Zeitplan": C.PLAN_NAMEN[p],
                        "Politikwechsel (Seeds 1/2/3)": " / ".join(prozent(x, 1) for x in s["wechsel_spaet"]),
                        "Lauf-Prüfpunkte nicht gut (Seeds 1/2/3)": " / ".join(prozent(x, 1) for x in s["schlecht_spaet"]),
                        "über 1,2 × Maßstab (Seeds 1/2/3)": " / ".join(prozent(x, 1) for x in s["zu_lang_spaet"]),
                        "am Ende gut (von 20)": " / ".join(str(x) for x in s["ende_gut"])})
st.table(plan_zeilen)
st.caption(
    "Prozentspalten: Lauf-Prüfpunkte im letzten Viertel (nach 75 000 Übergängen), 20 Läufe; drei Zufalls-Seeds zeigen die Streuung. „Nicht gut“ wertet schon einen einzigen nicht "
    "angekommenen Start; „über 1,2 × Maßstab“ rechnet ihn stattdessen mit 400 Schritten in das Mittel über alle 100 Starts ein."
)

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: SARSA oder Q-Learning?")
st.caption("Beide mit α = 0,5 und ε = 0,1. Der einzige Unterschied: SARSA rechnet mit der Schätzung der Richtung, die es als nächste fährt, Q-Learning mit der größten. Bei ε = 0 wären sie dasselbe.")
v_reihen = {v: ev.reihe(C.VERFAHREN_REIHE[v]) for v in C.VERFAHREN}
st.plotly_chart(figur_verfahren(v_reihen, verfahren), width="stretch", key="bild_verfahren")
kind, text = ev.verdict_verfahren(ev.summen("basis"), ev.summen("q"))
getattr(st, kind)(text)
kz_v = ev.kennzahlen(v_reihen[verfahren])
st.markdown(
    f"**{C.VERFAHREN_NAMEN[verfahren]}** (Zufalls-Seed 1): {kz_v['je_gut']} von 20 Läufen waren einmal gut, {kz_v['verloren']} davon später wieder nicht, am Ende gut "
    f"{kz_v['ende_gut']}; Politikwechsel im letzten Viertel {prozent(kz_v['wechsel_spaet'], 1)}, größtes Gewicht im Betrag am letzten Prüfpunkt {komma(kz_v['max_w'])}."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
kz_q0 = ev.kennzahlen(ev.reihe("q0_100"))
kz_k1 = ev.kennzahlen(ev.reihe("kacheln1"))
kz_k16 = ev.kennzahlen(ev.reihe("kacheln16"))
kz_a15 = ev.kennzahlen(ev.reihe("a15"))
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Startwerte 0** (optimistisch: jede Richtung wirkt erst verlockend) | Mit Startwert −100 sind am Ende {kz_q0['ende_gut']} statt {basis_kz['ende_gut']} von 20 Läufen gut (α = 0,5, ε = 0,1). |
| **8 × 8 Kacheln** (8 Raster) | Mit Kacheln so groß wie die ganze Fläche sind am Ende {kz_k1['ende_gut']} von 20 Läufen gut, mit 16 × 16 Kacheln {kz_k16['ende_gut']}. Zum Ankommen reichen hier schon sehr grobe Kacheln. |
| **Nicht zu großer Schritt** | Mit SARSA und α = 1,5 laufen die Gewichte davon: nach {ganz(kz_a15['davon'] or 0)} Übergängen liegt in jedem der 20 Läufe eines über 10⁹; einmal gut waren {kz_a15['je_gut']} von 20. |
| **100 000 Übergänge** | Was danach passiert, ist nicht gemessen. |
| **Lineare Näherung mit Kacheln** | Keine Netze. Ein Beweis, dass Q-Learning mit ε-gierigem Verhalten hier beschränkt bleiben muss, ist uns nicht bekannt: Die Ergebnisse zur Beschränktheit, die wir kennen (Meyn 2024; Liu, Xie, Zhang 2025), setzen eine weiche Erkundung (ε-Softmax mit angepasster Temperatur) und γ < 1 voraus; hier ist die Erkundung hart ε-gierig und γ = 1. Wann Schätzwerte davonlaufen, ist Gegenstand der Demo „Drei Zutaten“. |
| **Stetige Fläche, aber eine Aufgabe** | Die Zählungen gelten für diese Fläche (Regal, Ziel, Schrittlänge 0,05 mit Rauschen ±0,01), nicht für andere. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben: die Fläche $[0,1]^2$, vier Richtungen $a$, Belohnung $-1$ je Schritt, Ende im Zielfeld $x, y \ge 0{,}9$, $\gamma = 1$. Ein Zug ins Regal lässt den Roboter stehen, eine Wand klemmt ihn an den Rand.
Gesucht: Gewichte $w$, aus deren Summe über die aktiven Kacheln eine gute gierige Politik folgt. Die Formeln beschreiben das Lernen; die Auswertung und der Maßstab sind unten in Worten beschrieben.

| Symbol | Bedeutung |
|---|---|
| $s = (x, y)$ | Ort des Roboters |
| $a$ | Richtung: hoch, rechts, runter, links |
| $L = 8$ | Zahl der gegeneinander verschobenen Raster (Lagen) |
| $K = 8$ | Kacheln je Achse und Raster (eine Randkachel zusätzlich) |
| $i_1(s), \dots, i_L(s)$ | die $L$ aktiven Merkmale am Ort $s$ |
| $w_{i,a}$ | Gewicht von Merkmal $i$ für Richtung $a$ |
| $\hat q(s, a)$ | Schätzung: minus die erwarteten Restschritte |
| $\alpha$ | Schrittweite |
| $\varepsilon$ | Wahrscheinlichkeit einer zufälligen Richtung |

**Schätzung.** $\displaystyle \hat q(s, a) = \sum_{l=1}^{L} w_{i_l(s),\,a}$

**Lernen** nach dem Übergang $(s, a) \to s'$:
$\displaystyle \delta = -1 + \hat q(s', a') - \hat q(s, a)$ (SARSA, $a'$ die ε-gierig gewählte nächste Richtung) bzw.
$\delta = -1 + \max_{b} \hat q(s', b) - \hat q(s, a)$ (Q-Learning); im Zielfeld ist der Schätzwert des nächsten Ortes 0.
Dann $w_{i_l(s),\,a} \leftarrow w_{i_l(s),\,a} + (\alpha / L)\,\delta$ für $l = 1, \dots, L$. Die nächste Richtung wird in beiden Verfahren **vor** dieser Änderung gewählt.

**Fallend.** $\alpha_t = \alpha / (1 + t/20000)$ und gegebenenfalls $\varepsilon_t$ entsprechend, $t$ die Nummer des Übergangs.

**Mitnehmen.** Gierige Politik $\pi(s) = \arg\max_a \hat q(s, a)$, bei Gleichstand die erste Richtung in der genannten Reihenfolge; Abbruch einer Auswertungsfahrt nach 400 Schritten.

**Maßstab.** Kosten-bis-Ziel $V = 1 + \min_a \mathbb{E}\,V(s')$ (Zielfeld: 0) auf einem Gitter mit 201 × 201 Knoten, bilinear interpoliert, das Rauschen als 5 × 5 Punkte; danach gierig mit einem Schritt Vorausschau simuliert.
Ein Beweis der kürzesten Zeit ist das nicht.

**Literatur.** R. S. Sutton, A. G. Barto: *Reinforcement Learning: An Introduction*, 2. Auflage, MIT Press 2018, Abschnitt 9.5 (Kachelkodierung) und Kapitel 10 (Steuern mit Näherung; davon nur die Stellen zum Pendeln), in einer Textfassung gelesen.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
