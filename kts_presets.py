"""Permalink (Begrenzen), Presets und Lauf-Button."""

import random
from dataclasses import dataclass

import streamlit as st

import kts_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: object = None
    hi: object = None
    choices: tuple = ()       # erlaubte Werte (Auswahlfelder); leer: nur lo/hi


def _wahl(url, default, werte, caster=str):
    return SettingSpec(url, caster, default, werte[0], werte[-1], tuple(werte))


SETTING_SPECS = {
    "lauf_slider": SettingSpec("lauf", int, C.DEFAULT_LAUF, 1, C.LAEUFE),
    "stand_slider": _wahl("stand", C.DEFAULT_STAND, C.STAENDE, int),
    "lernen_wahl": _wahl("lernen", "mit", C.LERNEN),
    "fahren_wahl": _wahl("fahren", "aus", C.FAHREN),
    "alpha_wahl": _wahl("alpha", "0.5", C.ALPHA),
    "plan_wahl": _wahl("plan", "fest", C.PLAN),
    "verfahren_wahl": _wahl("verfahren", "sarsa", C.VERFAHREN),
}
PRESET_KEYS = {
    "lauf": "lauf_slider", "stand": "stand_slider", "lernen": "lernen_wahl", "fahren": "fahren_wahl",
    "alpha": "alpha_wahl", "plan": "plan_wahl", "verfahren": "verfahren_wahl",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def parse(state_key, text):
    """Ein Wert aus der Adresszeile; None, wenn er nicht passt. Zahlen werden auf die Grenzen begrenzt, bei Auswahlen zählt der nächste Wert."""
    spec = SETTING_SPECS[state_key]
    try:
        value = spec.caster(text)
    except (ValueError, TypeError):
        return None
    if spec.choices:
        if value in spec.choices:
            return value
        if spec.caster is int:
            return min(spec.choices, key=lambda w: abs(w - value))
        return None
    return max(spec.lo, min(spec.hi, value))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = parse(state_key, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte genau den aktuellen Einstellungen entsprechen, sonst None."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def zufaelliger_lauf():
    jetzt = st.session_state.get("lauf_slider", C.DEFAULT_LAUF)
    st.session_state["lauf_slider"] = random.choice([n for n in range(1, C.LAEUFE + 1) if n != jetzt])
