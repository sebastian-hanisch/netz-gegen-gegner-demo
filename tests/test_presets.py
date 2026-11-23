"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset unterscheidbar, Permalink (Begrenzen und Einrasten), erwartete Verdikt-Zeile je Preset."""

import pytest

import ngg_constants as C
import ngg_evaluation as E
import ngg_experiments as X
import ngg_presets as P


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_presetwerte_liegen_in_den_reglergrenzen():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            wert = preset[key]
            if spec.options is not None:
                assert wert in spec.options, (name, key, wert)
            else:
                assert spec.lo <= wert <= spec.hi, (name, key, wert)


def test_standard_preset_ist_die_voreinstellung_und_alle_presets_unterscheiden_sich():
    ersten = next(iter(C.PRESETS))
    assert ersten == "Eine Konstruktion (k = 1)" and P.DEFAULT_PRESET == ersten
    for key, state_key in P.PRESET_KEYS.items():
        assert C.PRESETS[ersten][key] == P.SETTING_SPECS[state_key].default, key
    kombis = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(kombis)) == len(kombis)
    for name, p in C.PRESETS.items():
        if name != ersten:
            assert any(p[k] != C.PRESETS[ersten][k] for k in p), name


def test_setting_specs_urls_eindeutig_und_defaults_gueltig():
    urls = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(set(urls)) == len(urls)
    for sk, s in P.SETTING_SPECS.items():
        if s.options is not None:
            assert s.default in s.options, sk
        else:
            assert s.lo <= s.default <= s.hi, sk


@pytest.mark.parametrize("state_key,eingabe,soll", [
    ("seed_input", 99, 29), ("seed_input", -3, 0), ("k_select", 5, 4), ("k_select", 600, 128), ("k_select", 20, 8), ("n_select", 1_000_000_000, 10_000_000), ("n_select", 40, 10),
    ("live_inst_slider", 99, 12), ("live_inst_slider", 1, 3), ("live_seeds_slider", 9, 5), ("netz_select", "kein-netz", None), ("netz_select", "zeiger", "zeiger"), ("familie_select", "hand", "hand"),
    ("gegner4_select", "ils_std", "ils_std"), ("gegner4_select", "x", None), ("kontroll_slider", 100, 30),
])
def test_clamp_begrenzt_und_rastet_ein(state_key, eingabe, soll):
    assert P.clamp(P.SETTING_SPECS[state_key], eingabe) == soll


def test_live_kosten_der_presets_unter_der_preset_grenze():
    """Jedes Preset rechnet live höchstens 0,5 Mio. Kandidatenbewertungen (Verlauf der Primäransicht: 6 Varianten, bis 24 320 K, Zufalls-Seeds der Voreinstellung)."""
    kosten = (4 * 24_320 + 2 * 34_960) * C.DEFAULT_LIVE_SEEDS
    assert kosten <= C.LIVE_PRESET_GRENZE
    for name, p in C.PRESETS.items():
        assert X.cap_live(p["k"], 6, C.DEFAULT_LIVE_INST, C.DEFAULT_LIVE_SEEDS)[2] <= C.LIVE_GRENZE, name


@pytest.mark.parametrize("name", [n for n in C.PRESETS if n not in ("Handbeispiel: fünf Orte", "Ausblick n = 50", "Gesamtkosten des Trainings")])
def test_erwartete_verdikt_zeile_je_preset(name, frozen, netz_tab):
    """Die erwartete Zeile je Preset (Werte der eingefrorenen Messung): welche Klasse das Netz gegen den besten eingestellten Gegner und gegen den besten Standard-Gegner hat."""
    p = C.PRESETS[name]
    netz, fam, k = p["netz"], p["familie"], p["k"]
    tuned = X.budget_vergleich(frozen, netz, fam, k, "tuned", netz_tab)
    std = X.budget_vergleich(frozen, netz, fam, k, "standard", netz_tab)
    kt, ks = tuned["methoden"][tuned["best"]], std["methoden"][std["best"]]
    erwartet = {
        "Eine Konstruktion (k = 1)": ("gegner", "netz"),                   # hinter den eingestellten Gegnern und Farthest Insertion; vor dem besten Standard-Gegner
        "Zwei Touren auf dem Gitter": ("gegner", "gleich"),                # gegen Standard-Gegner gleich gut (Vormessung: Netz noch vorn)
        "Acht Touren": ("gegner", "gegner"),
        "Viele Touren (k = 128)": ("gegner", "gegner"),
        "Cluster: früher Kipppunkt": ("gegner", "gegner"),
    }[name]
    assert (kt["klasse"], ks["klasse"]) == erwartet, (name, kt["klasse"], ks["klasse"])
    art, text = E.verdict_budget(netz, fam, k, tuned["K"], tuned["O"], X.variante_name(tuned["best"]), kt["v"], kt["lo"], kt["hi"], kt["klasse"], 0.0, "gleich", 0, 0, kt["m"])
    assert f"Bei {E.touren(k)}" in text


def test_preset_handbeispiel_und_ausblick_und_gesamtkosten():
    assert C.PRESETS["Handbeispiel: fünf Orte"]["familie"] == "hand" and C.PRESETS["Ausblick n = 50"]["spalten"] == "K" and C.PRESETS["Gesamtkosten des Trainings"]["N"] == 100_000


def test_preset_hilfe_acht_touren_nennt_den_gemessenen_abstand(frozen, netz_tab):
    """Die Hilfe sagt „weit vorn (0,07 gegen 6,12 %)“: bester eingestellter Gegner und Merkmalsnetz bei 8 Touren auf gleichverteilten Instanzen, Klasse „Gegner schlägt“, Abstand deutlich über der Marke."""
    r = X.budget_vergleich(frozen, "merkmal", "gleich", 8, "tuned", netz_tab)
    best = r["methoden"][r["best"]]
    assert (E.de(r["netz"]["mittel"]), E.de(best["mittel"])) == ("6,12", "0,07") and best["klasse"] == "gegner" and best["v"] < -4.0
    assert "0,07 gegen 6,12 %" in C.PRESET_HELP["Acht Touren"] and "klein" not in C.PRESET_HELP["Acht Touren"]
