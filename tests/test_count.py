"""Zählregel: K, O, Prüfrunde, Held-Karp-Übergänge an den Zahlen des Handbeispiels und der Formeln (Q5, Q2)."""

import pytest

import ngg_count as N


def test_konstruktion_und_budget():
    assert N.konstruktion_K(5) == 10 and N.konstruktion_K(20) == 190
    assert [N.budget_K(20, k) for k in (1, 8, 32, 128)] == [190, 1520, 6080, 24320]
    assert [N.budget_K(50, k) for k in (1, 8, 32, 128)] == [1225, 9800, 39200, 156800]


@pytest.mark.parametrize("n,soll", [(5, 50), (10, 375), (12, 582), (20, 1850), (50, 12875)])
def test_m_verschiedene_zuege(n, soll):
    assert N.kandidaten_M(n) == soll


def test_m_durch_aufzaehlung_der_kandidaten():
    """Zweiter Rechenweg: Segment ab Position s mit Länge L, Einfügekante außerhalb, Länge >= 2 in beiden Richtungen."""
    for n in (5, 8, 10, 12, 20):
        zahl = n * (n - 3) // 2
        for L in (1, 2, 3):
            for s in range(n):
                seg = {(s + q) % n for q in range(L)}
                for e in range(n):
                    if e in seg or (e + 1) % n in seg:
                        continue
                    zahl += 1 if L == 1 else 2
        assert zahl == N.kandidaten_M(n)


def test_pruefrunde_in_konstruktionen():
    assert round(N.kandidaten_M(20) / N.konstruktion_K(20), 1) == 9.7
    assert N.kandidaten_M(20) + 20 * 18 == 2210 and N.kandidaten_M(50) + 50 * 48 == 15275     # Zählweise der Vormessung (Einzelort doppelt)


def test_held_karp_uebergaenge():
    assert N.held_karp_uebergaenge(5) == 56
    assert N.held_karp_uebergaenge(20) == 44_826_662
    assert round(N.konstruktionen_je_held_karp(20)) == 235_930


def test_held_karp_uebergaenge_durch_zaehlen():
    """Teilmengen-DP in reinem Python, die bewerteten Übergänge gezählt (wie handbeispiele_06): n = 5 gleich 56, n = 6 gleich Formel."""
    for n in (4, 5, 6, 7):
        m = n - 1
        z = m                                   # Start: Ort 0 nach j
        for maske in range(1, 1 << m):
            for j in range(m):
                if maske >> j & 1:
                    z += sum(1 for k in range(m) if not (maske >> k) & 1)
        z += m                                  # Abschluss zurück nach 0
        assert z == N.held_karp_uebergaenge(n)


def test_operationen_der_netze():
    assert N.o_kodierer(20) == 211_200 and N.o_dekodierer(20) == 35_184 and N.o_zeiger(20) == 246_384
    assert N.o_zeiger(10) == 113_704
    assert N.o_merkmal(20) == 47_642
    assert N.o_klassisch(190) == 1520


def test_zaehler():
    z = N.Zaehler(konstruktion=190, zugauswertungen=1850)
    assert z.K == 2040 and z.ops == 8 * 2040
