"""Gesamtkosten und Break-even auf drei Wegen (Formel, Suche über beta'(N), Brute-Force über N), an den Spielzahlen des Handbeispiels und an einer gesetzten Gegnerkurve."""

import math

import pytest

import ngg_costs as K

SPIEL = [(10, 9.0), (20, 6.0), (30, 5.0), (50, 3.0)]        # Gegnerkurve des Handbeispiels: Budget -> Lücke


def test_kurve_ln_linear_und_umkehrung():
    assert K.luecke_bei(20, SPIEL) == 6.0 and K.luecke_bei(10, SPIEL) == 9.0
    zwischen = K.luecke_bei(math.sqrt(10 * 20), SPIEL)
    assert zwischen == pytest.approx(7.5)                    # Mitte im Logarithmus
    assert K.budget_fuer_luecke(5.0, SPIEL) == {"budget": pytest.approx(30.0), "status": "ok"}
    assert K.budget_fuer_luecke(7.5, SPIEL)["budget"] == pytest.approx(math.sqrt(200))


def test_randfaelle_der_kurve():
    assert K.budget_fuer_luecke(20.0, SPIEL) == {"budget": 10, "status": "schon_am_anfang"}
    assert K.budget_fuer_luecke(2.0, SPIEL) == {"budget": None, "status": "nicht_erreicht"}     # unter der kleinsten Stützstelle: nicht extrapoliert
    assert K.budget_fuer_luecke(3.0, SPIEL)["budget"] == pytest.approx(50.0)                   # Stützstelle gleich Lücke
    assert K.im_bereich(30, SPIEL) and not K.im_bereich(60, SPIEL)


def test_monotonisieren_nimmt_das_laufende_minimum():
    assert K.monotonisieren([(10, 5.0), (20, 6.0), (40, 3.0), (30, 4.0)]) == [(10.0, 5.0), (20.0, 5.0), (30.0, 4.0), (40.0, 3.0)]


def test_spielzahlen_von_hand():
    """Training 1 000, Einsatz 10 je Instanz bei 5 % Lücke; der Gegner braucht 30: N* = 1000 / 20 = 50; mit Einstellkosten 200: 800 / 20 = 40; gleicher Einsatz: nie."""
    assert K.break_even(1000, 0, 10, 30.0) == 50
    assert K.break_even(1000, 200, 10, 30.0) == 40
    assert K.break_even(1000, 0, 30, 30.0) is None and K.break_even(1000, 0, 40, 30.0) is None
    assert K.break_even(1000, 0, 10, None) is None


def test_drei_wege_geben_dasselbe_n_stern():
    E, e, c_n, q = 1000.0, 0.0, 10.0, 5.0
    c_g = K.budget_fuer_luecke(q, SPIEL)["budget"]
    formel = K.break_even(E, e, c_n, c_g)
    beta = K.break_even_beta(E, e, c_n, SPIEL, q)
    gitter = K.break_even_gitter(E, e, c_n, c_g, range(1, 200))
    assert formel == beta == gitter == 50
    # mit Einstellkosten
    assert K.break_even(E, 200.0, c_n, c_g) == K.break_even_beta(E, 200.0, c_n, SPIEL, q) == K.break_even_gitter(E, 200.0, c_n, c_g, range(1, 200)) == 40


def test_gegenprobe_beta_strich_bei_49_und_50():
    beta49, beta50 = K.beta_strich(49, 1000, 0, 10), K.beta_strich(50, 1000, 0, 10)
    assert beta49 == pytest.approx(30.408, abs=1e-3) and beta50 == pytest.approx(30.0)
    assert K.luecke_bei(beta49, SPIEL) < 5.0 <= K.luecke_bei(beta50, SPIEL) + 1e-12


def test_n_stern_waechst_mit_dem_training_und_faellt_mit_dem_gegnereinsatz():
    c_g = 30.0
    assert [K.break_even(E, 0, 10, c_g) for E in (500, 1000, 2000)] == [25, 50, 100]
    assert K.break_even(1000, 0, 10, 25.0) > K.break_even(1000, 0, 10, 30.0) > K.break_even(1000, 0, 10, 50.0)


def test_nie_genau_bei_gegnereinsatz_kleiner_gleich_netzeinsatz():
    for c_g in (5.0, 10.0, 10.0 + 1e-12):
        assert K.break_even(1e6, 0, 10.0, c_g) is None
    assert K.break_even(1e6, 0, 10.0, 10.5) is not None


def test_umrechnung_aus_m2_wie_im_plan():
    """Handbeispiel H8: Netz bei 190 K mit 9,41 %; 2-opt-Gegner Stützstellen 190 K 18,81 %, 380 K 6,85 %: 327,6 K; N* = 58 368 000 / (327,6 - 190) = 424 174; Einstellkosten 7 706 400."""
    g1n = [(190, 18.81), (380, 6.85), (570, 3.35), (760, 2.63), (1140, 1.88)]
    c_g = K.budget_fuer_luecke(9.41, g1n)["budget"]
    assert round(c_g, 1) == 327.6
    assert K.break_even(58_368_000, 0, 190, c_g) == 424_174 or abs(K.break_even(58_368_000, 0, 190, c_g) - 424_174) <= 50
    assert K.einstellkosten(4, 20, 3, 190 + 1520 + 6080 + 24320) == 7_706_400 and K.einstellkosten(12, 20, 3, 190 + 1520 + 6080 + 24320) == 23_119_200
    fi = K.break_even(58_368_000, 0, 190, 190)
    assert fi is None                                                       # gegen Farthest Insertion nie (gleiche K, kleinere Lücke)


def test_gesamtkostenkurven():
    assert K.kosten_netz([1, 10], 100.0, 2.0).tolist() == [102.0, 120.0]
    assert K.kosten_gegner([1, 10], 5.0, 7.0).tolist() == [12.0, 75.0]


def test_klasse_nstern_woerter():
    assert K.klasse_nstern(None) == "nie" and K.klasse_nstern(1000) == "sofort" and K.klasse_nstern(1001) == "erst nach vielen Instanzen"
    assert K.klasse_nstern(10 ** 6) == "erst nach vielen Instanzen" and K.klasse_nstern(10 ** 6 + 1) == "praktisch nie in dieser Größe"
