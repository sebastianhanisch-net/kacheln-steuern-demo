"""AppTest: Standard, jedes Preset (mit erwarteter Verdikt-Zeile), Permalink, Reglergrenzen, PDF erst auf Klick.

Ein App-Durchlauf kostet Sekunden (Aufbau der Figuren), deshalb prüfen mehrere Fälle nacheinander auf derselben App-Instanz."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import kts_constants as C
import kts_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 300
ARTEN = ("slider", "select_slider", "selectbox", "radio")

ERWARTET = {      # je Preset: (Verdikt-Art, Teil der Zeile)
    "Gierig nach 100 000 Übergängen": ("warning", "6 von 100 Starts kommen nicht an"),
    "Erkundung beim Fahren an": ("success", "mit Erkundung beim Fahren (ε = 0,05): alle 100 Starts kommen an"),
    "Ohne Erkundung gelernt": ("success", "gierig (ohne Erkundung): alle 100 Starts kommen an"),
    "Früher Stand: 10 000 Übergänge": ("warning", "100 von 100 Starts kommen nicht an"),
    "Schritt und Erkundung fallen": ("success", "ändert die Politik seltener und hat weniger schlechte Prüfpunkte"),
    "Großer Schritt: α = 1,5": ("warning", "Die Gewichte laufen davon: Nach 40 000 Übergängen"),
}


def _app(params=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    at.run()
    _sauber(at)
    return at


def _sauber(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error


def _verdikte(at, art: str) -> list:
    return [m.value for m in getattr(at, art)]


def _regler(at, key):
    for art in ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def test_standard_laedt_mit_allen_abschnitten():
    at = _app()
    ueberschriften = [s.value for s in at.subheader]
    for stueck in ("Experiment 1", "Experiment 2", "Experiment 3", "Experiment 4", "Wo die Annahmen enden"):
        assert any(stueck in u for u in ueberschriften), stueck
    assert [e.label for e in at.expander if e.label in ("So funktioniert Steuern mit Näherung", "📐 Mathematische Formulierung")] == [
        "So funktioniert Steuern mit Näherung", "📐 Mathematische Formulierung"]
    assert len(at.get("plotly_chart")) == 6


def test_jedes_preset_zeigt_seine_verdikt_zeile():
    assert set(ERWARTET) == set(C.PRESETS)
    at = _app()
    for name, (art, teil) in ERWARTET.items():
        at.sidebar.button(key=f"preset_{name}").click().run()
        _sauber(at)
        assert any(teil in t for t in _verdikte(at, art)), (name, art, teil, _verdikte(at, art))


def _haengetext(at) -> str:
    return next(m.value for m in at.markdown if "In den Fahrspuren oben" in m.value)


def test_haengetext_passt_zur_gezeigten_fahrt():
    """Der Text unter Experiment 1 zählt die ✕ der Fahrspuren: Stand, Lauf und Fahrmodus wie oben gewählt."""
    at = _app()
    assert "stehen 6 ✕" in _haengetext(at) and "liegen also am Rand des Regals" in _haengetext(at)
    at.sidebar.button(key="preset_Früher Stand: 10 000 Übergänge").click().run()
    _sauber(at)
    assert "stehen 100 ✕" in _haengetext(at) and "bei 45 davon" in _haengetext(at) and "liegen also am Rand" not in _haengetext(at)
    at.sidebar.button(key="preset_Erkundung beim Fahren an").click().run()
    _sauber(at)
    assert "✕" not in _haengetext(at) and "kommen alle Starts an" in _haengetext(at)


def test_jeder_regler_am_rand():
    at = _app()
    for key, spec in P.SETTING_SPECS.items():
        for rand in (spec.lo, spec.hi):
            _regler(at, key).set_value(rand).run()
            _sauber(at)
            assert at.session_state[key] == rand
        _regler(at, key).set_value(spec.default).run()


def test_alle_regler_am_minimum_und_am_maximum_zugleich():
    at = _app()
    for rand in ("lo", "hi"):
        for key, spec in P.SETTING_SPECS.items():
            _regler(at, key).set_value(getattr(spec, rand))
        at.run()
        _sauber(at)


def test_permalink_setzt_die_regler():
    at = _app({"lauf": "3", "stand": "20000", "lernen": "ohne", "fahren": "an", "alpha": "1.0", "plan": "ae", "verfahren": "q"})
    assert at.session_state["lauf_slider"] == 3 and at.session_state["stand_slider"] == 20_000
    assert at.session_state["lernen_wahl"] == "ohne" and at.session_state["verfahren_wahl"] == "q"


def test_pdf_erst_auf_klick_und_zufaelliger_lauf():
    at = _app()
    knopf = next(b for b in at.button if "PDF" in b.label)
    assert not at.get("download_button")
    knopf.click().run()
    _sauber(at)
    assert len(at.get("download_button")) == 1
    assert bytes(at.session_state["pdf"][1])[:4] == b"%PDF"
    vorher = at.session_state["lauf_slider"]
    next(b for b in at.sidebar.button if "Anderen Lauf" in b.label).click().run()
    _sauber(at)
    assert at.session_state["lauf_slider"] != vorher
    assert not at.get("download_button")            # andere Einstellung: der alte Bericht wird nicht mehr angeboten
