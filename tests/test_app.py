"""End-to-end Rauchtests mit Streamlits AppTest: Standardansicht, jedes Preset, jeder Regler an seinen Grenzen, die Texte der fünf Experimente, Reglermaximum der Live-Rechnung (Zeitgrenze), Handbeispiel."""

import os
import time

import pytest
from streamlit.testing.v1 import AppTest

import ngg_constants as C
import ngg_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio")


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def _alle_texte(at) -> str:
    return " ".join(x.value for x in list(at.markdown) + list(at.info) + list(at.warning) + list(at.success) + list(at.caption) + list(at.error))


def test_app_laedt_ohne_fehler_und_zeigt_alle_abschnitte():
    at = _fresh_app()
    text = _alle_texte(at)
    for teil in ("Eine Instanz, alle Verfahren", "Einstellung: sind die Gegner wirklich eingestellt", "Budget: wo schlägt das Netz", "Kontrollgegner", "Gesamtkosten", "Ausblick", "Wo die Annahmen enden"):
        assert teil in text or any(teil in s.value for s in at.subheader) or teil in " ".join(m.value for m in at.markdown), teil
    assert [e.label for e in at.expander][:2] == ["💬 In einfachen Worten", "So rechnet die Demo"] and at.expander[-1].label == "📐 Mathematische Formulierung"
    assert not at.error


def test_standardansicht_nennt_die_erwarteten_saetze():
    at = _fresh_app()
    text = _alle_texte(at)
    assert "Bei 1 Tour (K = 190" in text and "liegt das Merkmalsnetz auf gleichverteilt" in text
    assert "Mit 190 Kandidatenbewertungen je Instanz erreicht Farthest Insertion" in text
    assert "erst nach N*" in text or "nie aus" in text
    assert "Bei n = 50 liegt das Zeigernetz" in text and "182 von 200" in text
    assert "senkt die mittlere Lücke bei 1 Tour" in text


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, (name, [str(e) for e in at.exception])
    assert at.sidebar.selectbox(key="familie_select").value == C.PRESETS[name]["familie"]
    if C.PRESETS[name]["familie"] == "hand":
        assert "keine eingefrorene Messung für 5 Orte" in _alle_texte(at) or "Keine eingefrorene Messung" in _alle_texte(at)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jeder_regler_an_seinen_grenzen(state_key):
    spec = P.SETTING_SPECS[state_key]
    werte = [spec.options[0], spec.options[-1]] if spec.options is not None else [spec.lo, spec.hi]
    for wert in werte:
        at = _fresh_app()
        _regler(at, state_key).set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


def test_alle_buttons_laufen():
    labels = [b.label for b in _fresh_app().button]
    assert labels
    for index, label in enumerate(labels):
        if label in C.PRESETS:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_held_karp_knopf_zeigt_den_exakten_loeser():
    at = _fresh_app()
    at.button(key="hk_button").click().run(timeout=TIMEOUT)
    assert not at.exception
    assert "44 826 662" in _alle_texte(at) and "235 930" in _alle_texte(at)


def test_handbeispiel_zeigt_die_zahlen_von_hand():
    at = _fresh_app()
    at.sidebar.button(key="preset_Handbeispiel: fünf Orte").click().run(timeout=TIMEOUT)
    assert not at.exception
    t = " ".join(m.value for m in at.markdown)
    assert "| Optimum (Held-Karp) | 30 |" in t and "32" in t and "56 Übergänge" in t and "50 Zugkandidaten" in " ".join(c.value for c in at.markdown) + " " + _alle_texte(at)


def test_live_an_im_reglermaximum_haelt_die_zeitgrenze():
    """Worst-Case (DEMO-PLAYBOOK §1c): k = 128, Instanzen und Zufalls-Seeds am Maximum, Live-Rechnung an: begrenzt auf höchstens 1 000 000 Kandidatenbewertungen, in wenigen Sekunden."""
    at = _fresh_app()
    _regler(at, "k_select").set_value(128)
    _regler(at, "live_inst_slider").set_value(C.LIVE_INST_MAX)
    _regler(at, "live_seeds_slider").set_value(C.LIVE_SEEDS_MAX)
    _regler(at, "live_check").set_value("ein")
    t0 = time.time()
    at.run(timeout=TIMEOUT)
    dt = time.time() - t0
    assert not at.exception and dt < 60.0, dt
    assert "Begrenzt auf" in _alle_texte(at) and "Live-Probe" in " ".join(m.value for m in at.markdown)


def test_reglermaximum_verbesserung_und_30_instanzen():
    at = _fresh_app()
    _regler(at, "kontroll_slider").set_value(C.KONTROLL_INST_MAX)
    _regler(at, "verb_check").set_value("ein")
    t0 = time.time()
    at.run(timeout=TIMEOUT)
    assert not at.exception and time.time() - t0 < 60.0
    assert "Lücke nach Verbesserung" in " ".join(m.value for m in at.markdown) and "Mit n Touren (3 800 Kandidatenbewertungen)" in _alle_texte(at)


def test_beide_netze_beide_einstellungen():
    at = _fresh_app()
    _regler(at, "netz_select").set_value("beide")
    _regler(at, "einstellung_select").set_value("beide")
    at.run(timeout=TIMEOUT)
    assert not at.exception
    t = _alle_texte(at)
    assert "Zeigernetz" in t and "Merkmalsnetz" in t and "besten Gegner (" in t and "besten eingestellten Gegner" in t


def test_permalink_spiegelt_die_einstellungen():
    at = _fresh_app()
    _regler(at, "k_select").set_value(8)
    at.run(timeout=TIMEOUT)
    assert at.query_params["k"] == ["8"] or at.query_params["k"] == "8"
