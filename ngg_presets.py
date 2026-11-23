"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Button (Standardmuster aus dem Demo-Portfolio).

SETTING_SPECS: alle Regler der Seitenleiste; sie stehen im Permalink und entscheiden, welches Preset hervorgehoben ist. Auch die Regler einzelner Experimente stehen in der Seitenleiste
(unter ihrer Überschrift), damit jede Änderung die Hervorhebung des Presets aufhebt."""

from dataclasses import dataclass

import streamlit as st

import ngg_constants as C
from ngg_rng import SplitMix64


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None       # Auswahlregler: erlaubte Werte


SETTING_SPECS = {
    "familie_select": SettingSpec("familie", str, "gleich", options=C.FAMILIEN_AUSWAHL),
    "seed_input": SettingSpec("instanz", int, 0, 0, C.SEED_MAX),
    "netz_select": SettingSpec("netz", str, "merkmal", options=C.NETZE),
    "k_select": SettingSpec("k", int, 1, options=C.K_STUFEN),
    "einstellung_select": SettingSpec("einstellung", str, "beide", options=C.EINSTELLUNGEN),
    "verfahren_select": SettingSpec("verfahren", str, "neustart", options=C.GEGNER + C.KONTROLLEN),
    "gegner_select": SettingSpec("gegner", str, "neustart", options=C.GEGNER),
    "live_inst_slider": SettingSpec("liveinst", int, C.DEFAULT_LIVE_INST, C.LIVE_INST_MIN, C.LIVE_INST_MAX),
    "live_seeds_slider": SettingSpec("liveseeds", int, C.DEFAULT_LIVE_SEEDS, C.LIVE_SEEDS_MIN, C.LIVE_SEEDS_MAX),
    "live_check": SettingSpec("live", str, "aus", options=C.AUSWAHL_JA_NEIN[::-1]),
    "rang_check": SettingSpec("rangtest", str, "ein", options=C.AUSWAHL_JA_NEIN),
    "kontroll_slider": SettingSpec("kontrollinst", int, C.DEFAULT_KONTROLL_INST, C.KONTROLL_INST_MIN, C.KONTROLL_INST_MAX),
    "verb_check": SettingSpec("verbesserung", str, "aus", options=C.AUSWAHL_JA_NEIN[::-1]),
    "modus_select": SettingSpec("modus", str, "greedy", options=C.MODI),
    "gegner4_select": SettingSpec("gegner4", str, "neustart_tuned", options=C.VARIANTEN),
    "n_select": SettingSpec("instanzen", int, C.DEFAULT_N_INSTANZEN, options=C.N_STUFEN),
    "einstell_check": SettingSpec("einstellkosten", str, "ein", options=C.AUSWAHL_JA_NEIN),
    "spalten_select": SettingSpec("spalten", str, "K und O", options=C.SPALTEN),
}
PRESET_KEYS = {
    "familie": "familie_select", "seed": "seed_input", "netz": "netz_select", "k": "k_select", "einstellung": "einstellung_select", "modus": "modus_select", "gegner4": "gegner4_select",
    "N": "n_select", "spalten": "spalten_select",
}
DEFAULT_PRESET = next(iter(C.PRESETS))


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    """(Minimum, Maximum) eines Zahlenreglers."""
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key) -> tuple:
    """Erlaubte Werte eines Auswahlreglers."""
    return SETTING_SPECS[state_key].options


def clamp(spec: SettingSpec, value):
    """Wert aus der Adresszeile auf den Regler abbilden: Zahlen begrenzen, Auswahlwerte einrasten (Zahl: nächster Wert; Text: nur gültige)."""
    if spec.options is not None:
        if value in spec.options:
            return value
        if spec.caster in (int, float):
            return min(spec.options, key=lambda o: (abs(o - value), o))
        return None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            value = clamp(spec, value)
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
    """Alle Regler der Seitenleiste setzen: die des Presets auf seine Werte, alle übrigen auf ihren Standardwert (sonst bliebe ein früher geänderter Regler stehen und das Preset nicht hervorgehoben)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for state_key, spec in SETTING_SPECS.items():
        st.session_state[state_key] = C.PRESETS[name].get(preset_key_of.get(state_key), spec.default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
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
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_instance():
    """Neue Instanz: der nächste Zufalls-Seed aus einem SplitMix64-Strom, der mit der Zahl der bisherigen Klicks beginnt (kein numpy.random)."""
    klicks = st.session_state.get("zufalls_klicks", 0) + 1
    st.session_state["zufalls_klicks"] = klicks
    st.session_state["seed_input"] = SplitMix64(klicks * 7919 + int(st.session_state.get("seed_input", 0))).below(C.SEED_MAX + 1)
