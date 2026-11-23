"""Statistik: Friedman, Wilcoxon (exakt), Bonferroni, Wilson, Klassen, Bootstrap an den Zahlen des Handbeispiels und gegen scipy (Orakel, nur im Test)."""

import itertools

import numpy as np
import pytest

import ngg_stats as ST

M4 = np.array([[9.4, 6.9, 7.1], [8.0, 8.5, 5.0], [12.0, 4.0, 6.0], [10.0, 3.0, 3.0]])


def test_raenge_mit_gleichstand():
    assert ST.raenge([3.0, 3.0, 1.0]).tolist() == [2.5, 2.5, 1.0]
    assert np.array([ST.raenge(z) for z in M4]).tolist() == [[3, 1, 2], [2, 3, 1], [3, 1, 2], [3, 1.5, 1.5]]


def test_friedman_handbeispiel_von_hand():
    """Rangsummen 11, 6,5, 6,5; Q ohne Korrektur 3,375; Korrekturfaktor 1 - 6/96 = 0,9375; Q = 3,6."""
    r = ST.friedman(M4)
    assert r["rangsummen"] == [11.0, 6.5, 6.5] and r["Q"] == pytest.approx(3.6)
    assert r["p"] == pytest.approx(np.exp(-3.6 / 2.0), rel=1e-9)            # Chi-Quadrat mit 2 Freiheitsgraden: p = exp(-Q / 2)


def test_friedman_gegen_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    for _ in range(5):
        M = np.round(rng.normal(size=(30, 6)), 1)                            # mit Gleichständen
        res = stats.friedmanchisquare(*M.T)
        mine = ST.friedman(M)
        assert mine["Q"] == pytest.approx(res.statistic, rel=1e-9) and mine["p"] == pytest.approx(res.pvalue, rel=1e-7)


def test_chi2_sf_gegen_scipy():
    stats = pytest.importorskip("scipy.stats")
    for x, df in ((0.5, 1), (3.6, 2), (11.0, 5), (119.4, 5), (40.0, 7), (0.01, 3)):
        assert ST.chi2_sf(x, df) == pytest.approx(stats.chi2.sf(x, df), rel=1e-8)


def test_wilcoxon_handbeispiel_von_hand():
    """Fünf Differenzen +0,5, +1,2, -0,3, +2,0, +0,8: Betragsränge 2, 4, 1, 5, 3; W- = 1; p = 4/32 = 0,125; kleinster erreichbarer p bei fünf Blöcken 2/32."""
    d = [0.5, 1.2, -0.3, 2.0, 0.8]
    r = ST.wilcoxon_exakt(d)
    assert r["W_plus"] == 14 and r["W_minus"] == 1 and r["m"] == 5
    assert r["p"] == pytest.approx(0.125) and r["p_min"] == pytest.approx(0.0625)
    assert r["p_min"] > ST.bonferroni(0.05, 3)                                # nie unter dem Niveau 0,0167


def test_wilcoxon_gegen_aufzaehlung_der_vorzeichenmuster():
    rng = np.random.default_rng(2)
    for m in (4, 6, 9):
        d = rng.normal(size=m)
        raenge = ST.raenge(np.abs(d))
        w_plus = raenge[d > 0].sum()
        summen = [sum(r for r, v in zip(raenge, vz) if v) for vz in itertools.product((0, 1), repeat=m)]
        kleiner = min(w_plus, raenge.sum() - w_plus)
        p = min(1.0, 2.0 * sum(1 for s in summen if s <= kleiner + 1e-9) / 2 ** m)
        assert ST.wilcoxon_exakt(d)["p"] == pytest.approx(p)


def test_wilcoxon_gegen_scipy_ohne_gleichstaende():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    for m in (5, 12, 25, 30):
        d = rng.normal(size=m)
        assert ST.wilcoxon_exakt(d)["p"] == pytest.approx(stats.wilcoxon(d).pvalue, rel=1e-9)


def test_wilcoxon_nullen_und_leer():
    assert ST.wilcoxon_exakt([0.0, 0.0])["p"] == 1.0
    r = ST.wilcoxon_exakt([0.0, 1.0, 2.0, -0.5, 0.0])
    assert r["m"] == 3


def test_wilson_gegen_l1():
    for k, lo, hi in ((32, 11.6, 21.7), (184, 87.4, 95.0), (16, 5.0, 12.6), (56, 22.2, 34.6), (182, 86.2, 94.2)):
        a, b = ST.wilson(k, 200)
        assert (round(a, 1), round(b, 1)) == (lo, hi)


def test_klassen_an_den_marken():
    assert ST.klasse(0.33, 0.08, 0.65) == "netz"
    assert ST.klasse(-0.09, -0.22, 0.01) == "gleich"
    assert ST.klasse(-6.18, -8.0, -4.0) == "gegner"
    assert ST.klasse(0.15, 0.05, 0.30) == "klein"
    assert ST.klasse(0.25, 0.10, 0.5) == "netz" and ST.klasse(0.2499, 0.1, 0.4) == "klein" and ST.klasse(0.0999, 0.01, 0.2) == "gleich" and ST.klasse(0.5, -0.1, 1.0) == "gleich"
    assert ST.klasse(5.0, None, None) == "gleich"


def test_klasse_haengt_nur_von_vorzeichen_und_marken_ab():
    for v in (-3.0, -0.3, -0.15, -0.05, 0.05, 0.15, 0.3, 3.0):
        k1 = ST.klasse(v, v - 0.01, v + 0.01)
        k2 = ST.klasse(2 * v if abs(v) > 0.3 else v, v - 0.01, v + 0.01)
        assert k1 == k2 or abs(v) <= 0.3


def test_vergleich_und_bootstrap_sind_reproduzierbar():
    a = np.array([5.0, 6.0, 7.0, 8.0, 5.5, 6.5])
    b = a - 1.0
    r = ST.vergleich(a, b)
    assert r["v"] == pytest.approx(1.0) and r["klasse"] == "netz" and r["lo"] == pytest.approx(1.0) and r["m"] == 6
    assert ST.vergleich(a, b) == r
    assert ST.vergleich([1.0], [0.5])["klasse"] == "gleich" and ST.vergleich([1.0], [0.5])["lo"] is None


def test_bootstrap_intervall_enthaelt_das_mittel():
    x = np.linspace(-1, 3, 30)
    lo, hi = ST.bootstrap_ci(x)
    assert lo < x.mean() < hi
    assert ST.bootstrap_ci([1.0]) is None
