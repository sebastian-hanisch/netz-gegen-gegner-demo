"""Zählregel der Linie (ZUSCHNITT_2 §10, Q5), soweit Stück 6 sie braucht: Kandidatenbewertungen K und grobe Operationen O nebeneinander.

K: eine Konstruktion (Nächster Nachbar, Farthest Insertion, ein Durchlauf des Netzes) kostet n (n - 1) / 2 Kandidatenbewertungen, nie 1; eine Zufallstour kostet 1, ein Kick 1;
eine Zugauswertung der lokalen Suche (ein bewertetes Delta) kostet 1; eine volle Prüfrunde im Lokalminimum bewertet alle M(n) verschiedenen Züge.
O: die klassischen Verfahren kosten 8 Operationen je Kandidatenbewertung (Annahme, nur auf Zehnerpotenzen belastbar); die Netze nach den Formen der Matrixprodukte (Q5).
K begünstigt das Netz (ein Netzwert ist teurer als ein Vergleich), O benachteiligt es. Das Training steht als dritter Posten daneben. Zeit ist kein Befund."""

import math
from dataclasses import dataclass

import ngg_constants as C


def konstruktion_K(n: int) -> int:
    """Kandidatenbewertungen einer Konstruktion: n (n - 1) / 2."""
    return n * (n - 1) // 2


def budget_K(n: int, k: int) -> int:
    """Budget von k Konstruktionen in Kandidatenbewertungen."""
    return k * konstruktion_K(n)


def kandidaten_M(n: int) -> int:
    """Verschiedene Züge einer vollen Prüfrunde (2-opt und Or-opt, Segmente 1 bis 3, Q2): n (n - 3) / 2 + n [(n - 2) + 2 (n - 3) + 2 (n - 4)] = n (11 n - 35) / 2."""
    return n * (11 * n - 35) // 2


def kandidaten_2opt(n: int) -> int:
    """Züge einer reinen 2-opt-Prüfrunde: n (n - 3) / 2."""
    return n * (n - 3) // 2


def held_karp_uebergaenge(n: int) -> int:
    """Bewertete Übergänge des exakten Verfahrens bei festem Start: (n - 1) (n - 2) 2^(n - 3) + 2 (n - 1) (n = 5: 56, n = 20: 44 826 662)."""
    return (n - 1) * (n - 2) * 2 ** (n - 3) + 2 * (n - 1)


def konstruktionen_je_held_karp(n: int) -> float:
    """Wie viele Konstruktionen der exakte Löser kostet (n = 20: rund 235 930)."""
    return held_karp_uebergaenge(n) / konstruktion_K(n)


def o_klassisch(k: float) -> float:
    """Grobe Operationen für k Kandidatenbewertungen eines klassischen Verfahrens: 8 je Stück (Annahme)."""
    return C.OPS_JE_KANDIDAT * k


def _matmul(*formen) -> int:
    return sum(a * b * c for a, b, c in formen)


def o_kodierer(n: int, d: int = 32) -> int:
    """Zeigernetz, Kodierer (eine Schicht mit Attention und Vorwärtsnetz), aus den Formen der Produkte: n = 20, d = 32: 211 200."""
    formen = [(n, 2, d)] + [(n, d, d)] * 3 + [(n, d, n), (n, n, d), (n, d, d)] + [(n, d, 2 * d), (n, 2 * d, d)] + [(n, d, d)]
    return _matmul(*formen)


def o_dekodierer(n: int, d: int = 32) -> int:
    """Zeigernetz, Dekodierer einer Tour: n = 20, d = 32: 35 184 (nicht 34 160 der Vormessung)."""
    return _matmul(*([(1, d, d)] * 2 + [(1, d, d), (1, d, n)] * (n - 1))) + (n - 1) * 4 * n


def o_zeiger(n: int, d: int = 32) -> int:
    """Zeigernetz, eine Greedy-Tour: n = 20: 246 384."""
    return o_kodierer(n, d) + o_dekodierer(n, d)


def o_merkmal(n: int) -> int:
    """Merkmalsnetz (Konstruktion) einer Tour mit Merkmalsbildung und Maßstab s: n = 20: 47 642 (47 242 + n^2)."""
    bildung = (n - 1) * (2 * n * n + n * (8 + math.log2(n)))
    zeilen = konstruktion_K(n) * 144
    return round(bildung + zeilen) + n * n


@dataclass
class Zaehler:
    """Zählstand eines Verfahrens: Kandidatenbewertungen K (Konstruktionen, Kicks, Zugauswertungen) und deren Aufteilung."""

    konstruktion: int = 0
    zugauswertungen: int = 0

    @property
    def K(self) -> int:
        return self.konstruktion + self.zugauswertungen

    @property
    def ops(self) -> float:
        return o_klassisch(self.K)
