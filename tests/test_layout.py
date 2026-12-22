"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Die Tests unten stellen
sicher, dass wirklich JEDER Regler der Seitenleiste dort steht: sonst bliebe das Preset trotz Änderung markiert. Mehrere Fälle laufen
nacheinander auf derselben App-Instanz, weil jeder App-Durchlauf Sekunden kostet."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import kts_constants as C
import kts_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _markiert(at) -> list:
    return [name for name, typ in _typen(at).items() if typ == "primary"]


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht in der Seitenleiste")


def test_beim_start_kopf_presets_in_der_seitenleiste_und_alle_regler_erfasst():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))  # das Stylesheet setzt an der Klasse des Containers an
    assert at.title[0].value
    assert _markiert(at) == [next(iter(C.PRESETS))]
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    fehlt = schluessel - set(P.SETTING_SPECS)
    assert not fehlt, f"Regler {sorted(fehlt)} fehlen in SETTING_SPECS: ihre Änderung hebt das aktive Preset nicht auf"


def test_ein_preset_setzt_jeden_regler_und_bleibt_hervorgehoben():
    """Ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`): alle Regler vorher verstellen,
    dann anklicken; danach muss jeder Regler den Wert des Presets bzw. den Standard haben und nur dieses Preset markiert sein."""
    at = _app()
    preset_key_of = {state_key: key for key, state_key in P.PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        for state_key, spec in P.SETTING_SPECS.items():
            regler = _regler(at, state_key)
            regler.set_value(spec.hi if regler.value != spec.hi else spec.lo)
        at.run()
        at.sidebar.button(key=f"preset_{name}").click().run()
        assert not at.exception
        for state_key, spec in P.SETTING_SPECS.items():
            assert _regler(at, state_key).value == preset.get(preset_key_of.get(state_key), spec.default), (name, state_key)
        assert _markiert(at) == [name]
    at.run()
    assert _markiert(at) == [name]


def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf():
    """Nach dem Verstellen eines Reglers darf nur ein Preset markiert sein, dessen Werte genau passen (manche Presets unterscheiden sich
    vom Standard nur in einem Regler), sonst keines; das Standard-Preset nie."""
    at = _app()
    erstes = next(iter(C.PRESETS))
    preset_key_of = {state_key: key for key, state_key in P.PRESET_KEYS.items()}
    for state_key, spec in P.SETTING_SPECS.items():
        regler = _regler(at, state_key)
        wert = spec.hi if regler.value != spec.hi else spec.lo
        regler.set_value(wert).run()
        assert not at.exception
        stand = {k: s.default for k, s in P.SETTING_SPECS.items()} | {state_key: wert}
        passend = [n for n, preset in C.PRESETS.items() if all(preset.get(preset_key_of[k], P.SETTING_SPECS[k].default) == v for k, v in stand.items())]
        assert erstes not in passend and _markiert(at) == passend[:1], (state_key, wert)
        at.sidebar.button(key=f"preset_{erstes}").click().run()   # erneutes Anklicken markiert wieder
        assert _markiert(at) == [erstes]
