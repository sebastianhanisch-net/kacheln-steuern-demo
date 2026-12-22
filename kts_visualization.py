"""Plotly-Figuren (alle Achsen fest)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import kts_auswerten as aus
import kts_constants as C
import kts_welt as welt


def _karte(fig, hoehe=430):
    x0, x1, y0, y1 = welt.FLAECHE_REGAL
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=C.FARBE_REGAL, line=dict(width=0), layer="above")
    fig.add_shape(type="rect", x0=welt.FLAECHE_ZIEL, x1=1.0, y0=welt.FLAECHE_ZIEL, y1=1.0, fillcolor=C.FARBE_ZIEL, line=dict(width=0))
    fig.add_shape(type="rect", x0=0.0, x1=welt.START_SEITE, y0=0.0, y1=welt.START_SEITE, fillcolor=C.FARBE_START, line=dict(width=0))
    fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text="Regal", showarrow=False, font=dict(color="white"))
    fig.add_annotation(x=0.95, y=0.95, text="Ziel", showarrow=False)
    fig.add_annotation(x=0.1, y=0.02, text="Start", showarrow=False, yshift=6)
    fig.update_xaxes(range=[0, 1], fixedrange=True, showgrid=False, zeroline=False, constrain="domain")
    fig.update_yaxes(range=[0, 1], fixedrange=True, showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, constrain="domain")
    fig.update_layout(height=hoehe, margin=dict(l=30, r=10, t=10, b=30), showlegend=False)
    return fig


def figur_politik(W1: np.ndarray, kacheln: int, lagen: int, n: int = 16):
    """W1: (Merkmale, 4). Pfeile: gierige Richtung an n×n Punkten; Hintergrund: geschätzte Restschritte (−größter Schätzwert)."""
    g = (np.arange(n) + 0.5) / n
    fein = (np.arange(50) + 0.5) / 50
    punkte_fein = np.stack(np.meshgrid(fein, fein, indexing="ij"), axis=-1).reshape(-1, 2)
    werte = -aus.q_am_ort(W1[None], kacheln, lagen, punkte_fein)[0].max(axis=1)
    frei = ~(welt.im_regal(punkte_fein) | welt.im_ziel(punkte_fein))
    z = np.where(frei, werte, np.nan).reshape(50, 50).T
    punkte = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    punkte = punkte[~(welt.im_regal(punkte) | welt.im_ziel(punkte))]
    aktion = aus.gierige_aktion(W1[None], kacheln, lagen, punkte)[0]
    winkel = np.array([0, 90, 180, 270])[aktion]     # hoch, rechts, runter, links; Plotly dreht im Uhrzeigersinn ab „oben“
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=fein, y=fein, z=z, colorscale="YlGnBu", reversescale=True, showscale=True,
                             colorbar=dict(title=dict(text="Schätzung<br>Restschritte", side="top"), thickness=12, len=0.8, nticks=4),
                             hovertemplate="x %{x:.2f}, y %{y:.2f}<br>Schätzung %{z:.1f} Schritte<extra></extra>"))
    fig.add_trace(go.Scatter(x=punkte[:, 0], y=punkte[:, 1], mode="markers", marker=dict(symbol="arrow", size=11, angle=winkel, color="#222222", line=dict(width=0)),
                             hovertemplate=[f"gierig: {welt.AKTIONEN[a]}<extra></extra>" for a in aktion]))
    _karte(fig)
    fig.update_layout(margin=dict(l=30, r=80, t=10, b=30))
    return fig


def figur_spuren(erg: dict, zeigen: int = aus.STARTS):
    """erg: Ergebnis von auswerten.fahre(..., spur=True) für EINEN Lauf. Fahrten, die ankommen, in Grün, die anderen in Rot mit Endpunkt."""
    orte = erg["orte"][:, :zeigen]
    an = erg["angekommen"][0]
    schritte = erg["schritte"][0]
    fig = go.Figure()
    for angekommen, farbe, breite in ((True, C.FARBE_AN, 1.0), (False, C.FARBE_HAENGT, 1.5)):
        xs, ys = [], []
        for s in np.flatnonzero(an == angekommen):
            n = min(int(schritte[s]), orte.shape[0] - 1)
            stueck = np.round(orte[: n + 1, s], 3)
            xs.extend(stueck[:, 0].tolist() + [None])
            ys.extend(stueck[:, 1].tolist() + [None])
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=farbe, width=breite), hoverinfo="skip"))
    haengt = np.flatnonzero(~an)
    if len(haengt):
        ende = orte[-1, haengt]
        fig.add_trace(go.Scatter(x=ende[:, 0], y=ende[:, 1], mode="markers", marker=dict(symbol="x", size=11, color=C.FARBE_HAENGT, line=dict(width=1, color="black")),
                                 hovertemplate="hängt hier (x %{x:.2f}, y %{y:.2f})<extra></extra>"))
    return _karte(fig)


def figur_kacheln(x: float, y: float, kacheln: int = 8, lagen: int = 2):
    """Zwei der gegeneinander verschobenen Raster und die je Raster eine aktive Kachel am Ort (x, y)."""
    fig = go.Figure()
    farben = ["#2F6B65", "#c0392b"]
    for k in range(lagen):
        versatz_x = k / lagen / kacheln
        versatz_y = (3 * k % lagen) / lagen / kacheln
        for i in range(kacheln + 2):
            linie = i / kacheln - versatz_x
            if 0 <= linie <= 1:
                fig.add_shape(type="line", x0=linie, x1=linie, y0=0, y1=1, line=dict(color=farben[k], width=1, dash="solid" if k == 0 else "dot"))
            linie = i / kacheln - versatz_y
            if 0 <= linie <= 1:
                fig.add_shape(type="line", x0=0, x1=1, y0=linie, y1=linie, line=dict(color=farben[k], width=1, dash="solid" if k == 0 else "dot"))
        ix = min(int(x * kacheln + k / lagen), kacheln)
        iy = min(int(y * kacheln + (3 * k % lagen) / lagen), kacheln)
        links, unten = ix / kacheln - versatz_x, iy / kacheln - versatz_y
        fig.add_shape(type="rect", x0=max(links, 0), x1=min(links + 1 / kacheln, 1), y0=max(unten, 0), y1=min(unten + 1 / kacheln, 1),
                      fillcolor=farben[k], opacity=0.3, line=dict(color=farben[k], width=2))
    fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=10, color="black"), hovertemplate="Ort (%{x:.2f}, %{y:.2f})<extra></extra>"))
    fig.update_xaxes(range=[0, 1], fixedrange=True, showgrid=False, zeroline=False, constrain="domain")
    fig.update_yaxes(range=[0, 1], fixedrange=True, showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, constrain="domain")
    fig.update_layout(height=330, margin=dict(l=30, r=10, t=10, b=30), showlegend=False)
    return fig


def figur_verlauf(zeilen: dict, lauf: int, mass: float):
    """Oben: Schritte der gierigen Politik und Fahrlänge beim Lernen (ein Lauf). Unten: Läufe mit guter Politik je Prüfpunkt (alle 20)."""
    pp = zeilen["pruefpunkte"]
    i = lauf - 1
    an = [z[i] for z in zeilen["an"]]
    gierig = [zeilen["mittel"][p][i] for p in range(len(pp))]
    lern = [zeilen["lern_median"][p][i] for p in range(len(pp))]
    gut = [sum(z) for z in zeilen["gut"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08,
                        subplot_titles=(f"Lauf {lauf}: Schritte je Fahrt", "Alle 20 Läufe: wie viele haben eine gute Politik?"))
    fig.add_trace(go.Scatter(x=pp, y=lern, mode="lines", name="beim Lernen (Median der Fahrten im Abschnitt)", line=dict(color=C.FARBE_LERNEN, width=2),
                             hovertemplate="%{y:.0f} Schritte<extra>beim Lernen</extra>"), row=1, col=1)
    alle = [a == aus.STARTS for a in an]
    y_gierig = [g if g is not None else aus.GRENZE for g in gierig]
    fig.add_trace(go.Scatter(x=pp, y=[min(y, aus.GRENZE) for y in y_gierig], mode="lines+markers", name="gierig mitgenommen (Mittel der angekommenen)",
                             line=dict(color=C.FARBE_GIERIG, width=2), marker=dict(size=9, color=[C.FARBE_GIERIG if ok else "white" for ok in alle], line=dict(color=C.FARBE_GIERIG, width=2)),
                             customdata=an, hovertemplate="%{y:.1f} Schritte, %{customdata} von 100 Starts an<extra>gierig</extra>"), row=1, col=1)
    fig.add_hline(y=aus.GUT_FAKTOR * mass, line=dict(color="gray", dash="dash", width=1), row=1, col=1, annotation_text="1,2 × Maßstab", annotation_position="top right")
    if zeilen.get("abgebrochen_bei"):
        fig.add_vline(x=zeilen["abgebrochen_bei"], line=dict(color="black", dash="dot", width=1), row=1, col=1,
                      annotation_text="davongelaufen, ab hier nicht weitergelernt", annotation_position="bottom right")
    fig.add_trace(go.Bar(x=pp, y=gut, name="Läufe mit guter Politik", marker_color="#2F6B65", showlegend=False, hovertemplate="%{y} von 20<extra></extra>"), row=2, col=1)
    fig.update_yaxes(type="log", fixedrange=True, range=[np.log10(25), np.log10(1100)], tickvals=[30, 40, 60, 100, 200, 400, 1000], row=1, col=1)
    fig.update_yaxes(range=[0, 20], fixedrange=True, row=2, col=1)
    fig.update_xaxes(fixedrange=True, row=1, col=1)
    fig.update_xaxes(fixedrange=True, title_text="Übergänge beim Lernen", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=40, r=10, t=40, b=40), legend=dict(orientation="h", yanchor="bottom", y=-0.3, x=0))
    return fig


def figur_beruhigung(reihen: dict, gewaehlt: str):
    """reihen: {Plan: Zeilen}. Links: Politikwechsel je Prüfpunkt (Mittel der Läufe); rechts: Anteil nicht guter Läufe."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Politikwechsel je Prüfpunkt", "Läufe ohne gute Politik"), horizontal_spacing=0.1)
    for plan, z in reihen.items():
        dick = 3.0 if plan == gewaehlt else 1.3
        pp = z["pruefpunkte"]
        wechsel = [None if w is None else 100.0 * float(np.mean(w)) for w in z["wechsel"]]
        schlecht = [100.0 * (1.0 - sum(g) / len(g)) for g in z["gut"]]
        for col, werte in ((1, wechsel), (2, schlecht)):
            fig.add_trace(go.Scatter(x=pp, y=werte, mode="lines", name=C.PLAN_NAMEN[plan], legendgroup=plan, showlegend=col == 1,
                                     line=dict(color=C.FARBE_PLAN[plan], width=dick), hovertemplate="%{y:.1f} %<extra>" + C.PLAN_NAMEN[plan] + "</extra>"), row=1, col=col)
    fig.update_yaxes(fixedrange=True, range=[0, 60], ticksuffix=" %", row=1, col=1)
    fig.update_yaxes(fixedrange=True, range=[0, 100], ticksuffix=" %", row=1, col=2)
    fig.update_xaxes(fixedrange=True, title_text="Übergänge")
    fig.update_layout(height=320, margin=dict(l=40, r=10, t=40, b=40), legend=dict(orientation="h", yanchor="bottom", y=-0.38, x=0))
    return fig


def figur_verfahren(reihen: dict, gewaehlt: str):
    """reihen: {Verfahren: Zeilen}. Links: Läufe mit guter Politik; rechts: angekommene Starts je Prüfpunkt."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Läufe mit guter Politik", "Starts, die gierig ankommen"), horizontal_spacing=0.1)
    for v, z in reihen.items():
        dick = 3.0 if v == gewaehlt else 1.3
        pp = z["pruefpunkte"]
        gut = [sum(g) for g in z["gut"]]
        an = [100.0 * sum(a) / (len(a) * aus.STARTS) for a in z["an"]]
        for col, werte, form in ((1, gut, "%{y} von 20"), (2, an, "%{y:.1f} %")):
            fig.add_trace(go.Scatter(x=pp, y=werte, mode="lines", name=C.VERFAHREN_NAMEN[v], legendgroup=v, showlegend=col == 1,
                                     line=dict(color=C.FARBE_VERFAHREN[v], width=dick), hovertemplate=form + "<extra>" + C.VERFAHREN_NAMEN[v] + "</extra>"), row=1, col=col)
    fig.update_yaxes(fixedrange=True, range=[0, 20], row=1, col=1)
    fig.update_yaxes(fixedrange=True, range=[0, 100], ticksuffix=" %", row=1, col=2)
    fig.update_xaxes(fixedrange=True, title_text="Übergänge")
    fig.update_layout(height=320, margin=dict(l=40, r=10, t=40, b=40), legend=dict(orientation="h", yanchor="bottom", y=-0.38, x=0))
    return fig
