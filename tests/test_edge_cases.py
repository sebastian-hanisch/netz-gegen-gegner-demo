"""Randfälle: Handbeispiel mit allen Gegnern, Budget kleiner als eine Konstruktion, k = 1 und k = 128, weniger als 3 Instanzen, fünf Blöcke im Rangtest, Stützstelle gleich Lücke, Lücke unter der kleinsten Stützstelle."""

import numpy as np
import pytest

import ngg_constants as C
import ngg_costs as K
import ngg_evaluation as E
import ngg_experiments as X
import ngg_stats as ST


def test_handbeispiel_zahlen_aus_den_umsetzungen():
    h = X.hand_zahlen()
    assert h["nn_laenge"] == 32 and h["fi_laenge"] == h["opt"] == 30.0 and h["k_nn"] == h["k_fi"] == 10


def test_weniger_als_drei_instanzen_meldung_statt_rechnung():
    for art, text in (E.verdict_einstellung("neustart", 20, 12, 1, 1, 2, 1.0, 0.5, None, None), E.verdict_budget("merkmal", "gleich", 1, 190, 1, "A", 1.0, None, None, "gleich", 1.0, "gleich", 0, 0, 1),
                      E.verdict_kontrolle(190, 1.0, 2.0, 3.0, "zeiger", 2, 5, "netz", "netz", 1.0, 1.0)):
        assert art == "info" and text.startswith("Zu wenige")


def test_rangtest_mit_fuenf_bloecken_ist_nicht_aussagekraeftig():
    d = [0.5, 1.2, -0.3, 2.0, 0.8]
    assert ST.wilcoxon_exakt(d)["p_min"] == pytest.approx(0.0625)
    assert "nicht aussagekräftig" in E.rangtest_zeile(5, 3, 0.4, [("A", ST.wilcoxon_exakt(d)["p"], 0.0625)], ST.bonferroni(0.05, 3))


def test_stuetzstelle_gleich_luecke_und_unter_der_kleinsten():
    kurve = [(190, 10.0), (380, 5.0), (760, 2.0)]
    assert K.budget_fuer_luecke(5.0, kurve)["budget"] == pytest.approx(380.0)
    assert K.budget_fuer_luecke(2.0, kurve)["budget"] == pytest.approx(760.0)
    assert K.budget_fuer_luecke(1.999, kurve)["status"] == "nicht_erreicht"
    assert K.budget_fuer_luecke(10.0, kurve) == {"budget": 190, "status": "schon_am_anfang"}


def test_budgets_am_rand_der_reglerstufen():
    assert C.K_STUFEN[0] == 1 and C.K_STUFEN[-1] == 128 and 190 * 128 == 24_320
    assert X.cap_live(1, 6, 12, 5)[3] is False                       # 1 Tour: 6 × 190 × 12 × 5 = 68 400, nichts zu begrenzen
    m, s, kosten, begrenzt, _ = X.cap_live(128, 6, 3, 1)             # kleinster Fall: 437 760 unter der Grenze
    assert (m, s) == (3, 1) and kosten == 437_760 and not begrenzt


def test_netz_modus_je_k():
    assert X.netz_modus_fuer(1) == "greedy" and X.netz_modus_fuer(2) == "sampling" and X.netz_modus_fuer(128) == "sampling"


def test_gegner_gaps_haben_alle_budgets_und_varianten(frozen):
    for fam in C.FAMILIEN:
        for v in X.varianten_liste("beide"):
            for k in C.K_STUFEN:
                a = X.gap_gegner(frozen, fam, v, k)
                assert a.shape == (10, 30) and np.isfinite(a).all()
