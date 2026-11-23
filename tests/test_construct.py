"""Konstruktionen am Handbeispiel (von Hand) und Eigenschaften: Nächster Nachbar, Farthest Insertion, Zufallstour, Mehrfachstart; K nach Regel §10."""

import itertools

import pytest

import ngg_construct as CO
import ngg_scenario as S
from ngg_rngvec import UStream


def test_naechster_nachbar_handbeispiel(D5):
    t, k = CO.naechster_nachbar(D5, 0)
    assert t == [0, 4, 1, 2, 3] and CO.laenge(D5, t) == pytest.approx(32.0) and k == 10      # Gleichstand 1, 2, 3 nach kleinstem Index


def test_farthest_insertion_handbeispiel(D5):
    t, k = CO.farthest_insertion(D5, 0)
    assert t == [0, 1, 4, 2, 3] and CO.laenge(D5, t) == pytest.approx(30.0) and k == 10      # das Optimum


def test_zufallstour_mittel_ueber_alle_touren(D5):
    """Mittel über alle 12 verschiedenen Touren = n mal mittlere Paar-Entfernung = 5 x 6,8 = 34 (Handbeispiel)."""
    laengen = {}
    for p in itertools.permutations(range(1, 5)):
        t = (0,) + p
        laengen[min(t, (0,) + t[:0:-1])] = CO.laenge(D5, list(t))
    assert len(laengen) == 12 and sum(laengen.values()) / 12 == pytest.approx(34.0)
    t, k = CO.zufallstour(5, UStream(1))
    assert sorted(t) == list(range(5)) and k == 1


@pytest.mark.parametrize("n", [6, 12, 20])
def test_touren_sind_permutationen_und_k_stimmt(n):
    _, D = S.make_instance("cluster", n, 2)
    for bau in (CO.naechster_nachbar, CO.farthest_insertion):
        for start in (0, n - 1):
            t, k = bau(D, start)
            assert sorted(t) == list(range(n)) and t[0] == start and k == n * (n - 1) // 2


def test_mehrfachstart_mehr_starts_nie_schlechter():
    _, D = S.make_instance("gleich", 20, 7)
    t1, l1, k1, s1 = CO.mehrfachstart(D, "nn", 1, UStream(5))
    t20, l20, k20, s20 = CO.mehrfachstart(D, "nn", 20, UStream(5))
    t32, l32, k32, s32 = CO.mehrfachstart(D, "nn", 32, UStream(5))
    assert l20 <= l1 and l32 == l20 and (s1, s20, s32) == (1, 20, 20) and (k1, k20, k32) == (190, 3800, 3800)


def test_verlauf_mehrfach_ist_monoton_und_gleich_dem_mehrfachstart():
    _, D = S.make_instance("gleich", 20, 8)
    folge = CO.verlauf_mehrfach(D, "fi", UStream(9))
    laengen = [f[1] for f in folge]
    assert laengen == sorted(laengen, reverse=True) and [f[0] for f in folge] == [190 * (i + 1) for i in range(20)]
    assert CO.mehrfachstart(D, "fi", 7, UStream(9))[1] == laengen[6]


def test_gleiche_zufalls_seeds_gleiche_tour():
    a = CO.zufallstour(20, UStream(3))[0]
    assert a == CO.zufallstour(20, UStream(3))[0] and a != CO.zufallstour(20, UStream(4))[0]
