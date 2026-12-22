"""Presets und Permalink: gültige Werte, Standard-Preset gleich Standardeinstellung, Werte aus der Adresszeile."""

import kts_constants as C
import kts_messung as M
import kts_presets as P


def test_jedes_preset_hat_eine_hilfe_und_gueltige_werte():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert C.PRESET_HELP[name]
        assert set(preset) <= set(P.PRESET_KEYS), name
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.choices:
                assert wert in spec.choices, (name, key)
            else:
                assert spec.lo <= wert <= spec.hi, (name, key)


def test_erstes_preset_ist_die_standardeinstellung():
    assert next(iter(C.PRESETS.values())) == {}


def test_alle_regler_haben_einen_presetschluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_auswahlwerte_passen_zu_den_messreihen():
    assert C.STAENDE == M.STAENDE and set(M.STAENDE) <= set(M.PRUEFPUNKTE)
    assert C.LAEUFE == M.LAEUFE
    for tabelle in (C.LERNEN_REIHE, C.ALPHA_REIHE, C.PLAN_REIHE, C.VERFAHREN_REIHE):
        for name in tabelle.values():
            assert name in M.EINSTELLUNGEN
    assert set(C.LERNEN_REIHE.values()) == set(M.GESPEICHERT)
    for alpha, name in C.ALPHA_REIHE.items():
        assert M.EINSTELLUNGEN[name].alpha == float(alpha)


def test_adresszeile_wird_begrenzt_und_ungueltiges_verworfen():
    assert P.parse("lauf_slider", "99") == 20 and P.parse("lauf_slider", "-3") == 1 and P.parse("lauf_slider", "x") is None
    assert P.parse("stand_slider", "12000") == 10_000 and P.parse("stand_slider", "1000000") == 100_000
    assert P.parse("alpha_wahl", "0.2") == "0.2" and P.parse("alpha_wahl", "0.3") is None
    assert P.parse("lernen_wahl", "ohne") == "ohne" and P.parse("verfahren_wahl", "xyz") is None
