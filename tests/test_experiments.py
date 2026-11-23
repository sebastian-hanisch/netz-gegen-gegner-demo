"""Experimente: Obergrenze der Live-Rechnung, Vergleich Netz gegen Gegner in K und O, Zählung über die Familien, Gesamtkosten, Handbeispiel."""

import numpy as np
import pytest

import ngg_constants as C
import ngg_experiments as X
from ngg_count import budget_K


def test_cap_live_haelt_die_grenze_an_jedem_reglermaximum():
    for k in C.K_STUFEN:
        for varianten in (1, 2, 3, 6):
            for inst in (C.LIVE_INST_MIN, 6, C.LIVE_INST_MAX):
                for seeds in range(C.LIVE_SEEDS_MIN, C.LIVE_SEEDS_MAX + 1):
                    m, s, kosten, begrenzt, meldung = X.cap_live(k, varianten, inst, seeds)
                    assert kosten <= C.LIVE_GRENZE and C.LIVE_INST_MIN <= m <= inst and 1 <= s <= seeds
                    assert (kosten == X.live_cost(k, varianten, inst, seeds)) == (not begrenzt) and bool(meldung) == begrenzt


def test_cap_live_beispiel_aus_dem_plan():
    """k = 32, 8 Instanzen, 3 Zufalls-Seeds, 2 Einstellungen: 6 080 K × 8 × 3 × 2 = 291 840 (Plan: 292 Tsd.), unter der Grenze."""
    assert X.live_cost(32, 2, 8, 3) == 291_840 and X.cap_live(32, 2, 8, 3)[3] is False
    m, s, kosten, begrenzt, meldung = X.cap_live(128, 6, 12, 5)
    assert begrenzt and kosten <= 1_000_000 and "Begrenzt auf" in meldung


def test_hand_zahlen():
    h = X.hand_zahlen()
    assert h["nn"] == [0, 4, 1, 2, 3] and h["nn_laenge"] == 32 and h["k_nn"] == 10 and h["fi"] == [0, 1, 4, 2, 3] and h["fi_laenge"] == 30 and h["opt"] == pytest.approx(30.0)
    assert h["zufall_mittel"] == pytest.approx(34.0) and h["delta_0_2"] == pytest.approx(-2.0) and h["M"] == 50 and h["kandidaten_2opt"] == 5 and h["luecke_nn"] == pytest.approx(100 * 2 / 30)


def test_interpolation_und_rand():
    xs = [190, 380, 760]
    w = np.array([[10.0, 20.0], [6.0, 12.0], [2.0, 4.0]])
    assert X.interp_ln(xs, w, 380)[0].tolist() == [6.0, 12.0] and X.interp_ln(xs, w, 100)[0].tolist() == [10.0, 20.0]
    wert, ober = X.interp_ln(xs, w, 5000)
    assert wert.tolist() == [2.0, 4.0] and ober is True
    assert X.interp_ln(xs, w, float(np.sqrt(190 * 380)))[0].tolist() == pytest.approx([8.0, 16.0])


def test_budget_vergleich_ist_in_sich_stimmig(frozen, netz_tab):
    for netz in ("zeiger", "merkmal"):
        for k in (1, 2, 8):
            r = X.budget_vergleich(frozen, netz, "gleich", k, "tuned", netz_tab)
            m = r["methoden"]
            gegner = [v for v in m if v not in C.KONTROLLEN]
            assert r["best"] == min(gegner, key=lambda v: m[v]["mittel"]) and r["best_kontrolle"] == min(C.KONTROLLEN, key=lambda v: m[v]["mittel"]) and r["K"] == 190 * k
            for v, e in m.items():
                assert e["v"] == pytest.approx(e["mittel"] - r["netz"]["mittel"], abs=1e-9)           # v = Gegner minus Netz
                assert e["klasse"] in ("netz", "gegner", "gleich", "klein")
            assert set(m) == set(X.varianten_liste("tuned")) and len(X.varianten_liste("beide")) == 8


def test_netz_schlaegt_standard_gegner_bei_einer_konstruktion_aber_nicht_farthest_insertion(frozen, netz_tab):
    r = X.budget_vergleich(frozen, "merkmal", "gleich", 1, "standard", netz_tab)
    assert r["methoden"]["neustart_std"]["klasse"] == "netz" and r["methoden"]["nn_mehrfach"]["klasse"] in ("netz", "klein", "gleich")
    assert r["methoden"]["fi_mehrfach"]["klasse"] == "gegner" and r["best_kontrolle"] == "fi_mehrfach" and r["best"] in ("ils_std", "neustart_std", "anneal_std")
    assert r["methoden"][r["best"]]["klasse"] == "netz"                                         # vor dem besten Standard-Gegner (alle starten mit Zufalls- oder Nächster-Nachbar-Tour)


def test_o_ansicht_gibt_dem_gegner_o_durch_8_und_markiert_die_obergrenze(frozen, netz_tab):
    r = X.budget_vergleich(frozen, "zeiger", "gleich", 1, "tuned", netz_tab)
    assert r["k_gegner_o"] == pytest.approx(r["O"] / 8) and r["obergrenze"] is True          # 246 384 / 8 = 30 798 > 24 320
    r = X.budget_vergleich(frozen, "merkmal", "gleich", 1, "tuned", netz_tab)
    assert r["obergrenze"] is False and r["k_gegner_o"] == pytest.approx(5955.3, abs=0.1)


def test_zaehle_familien_und_kipppunkt(frozen, netz_tab):
    z = X.zaehle_familien(frozen, "merkmal", 1, "tuned", netz_tab)
    assert z["gemessen"] == 3 and 0 <= z["z_K"] <= 3 and 0 <= z["z_O"] <= 3 and z["z_O"] <= z["z_K"] + 3
    zs = X.zaehle_familien(frozen, "merkmal", 1, "standard", netz_tab)
    assert zs["z_K"] >= z["z_K"]                                                               # gegen Standard-Gegner gewinnt das Netz mindestens so oft
    kp = X.kipppunkt(frozen, "merkmal", "gleich", "standard", netz_tab)
    assert kp is None or kp in (2, 3, 4, 6, 8)


def test_fehlende_zelle_gibt_none(frozen, netz_tab):
    import copy

    t = copy.deepcopy(netz_tab)
    del t["netze"]["zeiger"]["zellen"]["gitter"]["modi"]["sampling_8"]
    assert X.budget_vergleich(frozen, "zeiger", "gitter", 8, "tuned", t) is None
    assert X.zaehle_familien(frozen, "zeiger", 8, "tuned", t)["gemessen"] == 2
    assert X.gesamtkosten(frozen, "zeiger", "sampling", 8, "nn_mehrfach", True, "gitter", t) is None
    assert X.rangtest(frozen, "zeiger", "gitter", 8, "tuned", t) is None


def test_rangtest(frozen, netz_tab):
    rt = X.rangtest(frozen, "merkmal", "gleich", 8, "tuned", netz_tab)
    assert rt["m"] == 30 and len(rt["namen"]) == 6 and len(rt["wilcoxon"]) == 5 and rt["alpha_bonf"] == pytest.approx(0.01)
    assert 0.0 <= rt["friedman"]["p"] <= 1.0 and all(0.0 <= p <= 1.0 for _, p, _ in rt["wilcoxon"])


def test_gesamtkosten_nie_und_n_stern(frozen, netz_tab):
    g = X.gesamtkosten(frozen, "merkmal", "greedy", 1, "fi_mehrfach", True, "gleich", netz_tab)
    assert g["nstar"] is None and g["nstar_o"] is None and g["c_g"] == 190 and g["c_n"] == 190 and g["E"] == 182_400_000        # gegen Farthest Insertion: nie
    g = X.gesamtkosten(frozen, "merkmal", "greedy", 1, "nn_mehrfach", True, "gleich", netz_tab)
    assert g["nstar"] is not None and g["nstar"] == g["nstar_beta"] and g["c_g"] > g["c_n"] and g["nstar_o"] is None
    assert g["nstar"] == pytest.approx(g["E"] / (g["c_g"] - g["c_n"]), abs=1)
    g_std = X.gesamtkosten(frozen, "merkmal", "greedy", 1, "neustart_std", True, "gleich", netz_tab)
    assert g_std["e_g"] == 0.0                                                                   # Standard: keine Einstellkosten
    g_t = X.gesamtkosten(frozen, "merkmal", "mehrfach", 1, "ils_tuned", True, "gleich", netz_tab)
    assert g_t["e_g"] > 0 and X.gesamtkosten(frozen, "merkmal", "mehrfach", 1, "ils_tuned", False, "gleich", netz_tab)["e_g"] == 0.0
    nicht = X.gesamtkosten(frozen, "merkmal", "mehrfach", 1, "nn_mehrfach", True, "gleich", netz_tab)
    assert nicht["budget"]["status"] == "nicht_erreicht" and nicht["nstar"] is None and nicht["c_g"] is None          # unter der kleinsten gemessenen Lücke: nicht extrapoliert
    train_o = X.gesamtkosten(frozen, "zeiger", "greedy", 1, "nn_mehrfach", True, "gleich", netz_tab)["E_O"]
    assert train_o == pytest.approx(960_000 * 3 * 246_384.0, rel=1e-9)                           # 7,1·10^11


def test_einstellung_wirkung(frozen):
    w = X.einstellung_wirkung(frozen, "neustart", "gleich", 32)
    assert w["identisch"] and w["d"] == 0.0 and w["r"] == 12 and w["m_t"] == 20
    w = X.einstellung_wirkung(frozen, "neustart", "gleich", 1)
    assert not w["identisch"] and w["d"] > 10 and w["lo"] > 0 and w["e_f"] == 12 * 20 * 3 * 190


def test_kurven_sind_monoton_und_im_messbereich(frozen):
    for fam in C.FAMILIEN:
        for v in X.varianten_liste("beide"):
            k = X.kurve(frozen, fam, v)
            assert [b for b, _ in k] == [budget_K(20, kk) for kk in C.K_STUFEN] and all(a[1] >= b[1] - 1e-12 for a, b in zip(k, k[1:]))
