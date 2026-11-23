"""Konstruktionen: Nächster Nachbar, Farthest Insertion (Einfügeverfahren), Zufallstour, Mehrfachstart (eigene Umsetzungen, Q7).

Zählung nach Regel §10: eine Konstruktion kostet n (n - 1) / 2 Kandidatenbewertungen (Nächster Nachbar: je Schritt alle unbesuchten Orte; Farthest Insertion: die Abstandsliste der Tour wird je
Einfügung neu bewertet, gezählt wird wie beim Nächsten Nachbarn), eine Zufallstour kostet 1. `D` ist eine Liste von Listen (schneller Zugriff in der Schleife). Gleichstände: kleinster Index."""

import numpy as np

from ngg_count import konstruktion_K
from ngg_rngvec import UStream


def naechster_nachbar(D, start: int = 0):
    """(Tour, K) der Nächster-Nachbar-Tour ab `start`; bei gleichem Abstand gewinnt der kleinere Index."""
    n = len(D)
    unbesucht = list(range(n))
    unbesucht.remove(start)
    tour, cur = [start], start
    k = 0
    while unbesucht:
        zeile = D[cur]
        best, bd = -1, 1e300
        for j in unbesucht:
            k += 1
            if zeile[j] < bd:
                bd, best = zeile[j], j
        tour.append(best)
        unbesucht.remove(best)
        cur = best
    return tour, k


def farthest_insertion(D, start: int = 0):
    """(Tour, K) des Einfügeverfahrens: ab `start` der entfernteste Ort, dann jeweils der Ort mit dem größten Abstand zur Tour an die billigste Kante (Gleichstand: kleinster Index, erste Kante)."""
    n = len(D)
    zeile = D[start]
    erst = max((j for j in range(n) if j != start), key=lambda j: (zeile[j], -j))
    tour = [start, erst]
    abstand = [min(D[j][start], D[j][erst]) for j in range(n)]
    frei = [j for j in range(n) if j != start and j != erst]
    while frei:
        c = max(frei, key=lambda j: (abstand[j], -j))
        m = len(tour)
        bestk, bestp = 1e300, 0
        rc = D[c]
        for i in range(m):
            a, b = tour[i], tour[(i + 1) % m]
            kosten = rc[a] + rc[b] - D[a][b]
            if kosten < bestk:
                bestk, bestp = kosten, i
        tour.insert(bestp + 1, c)
        frei.remove(c)
        for j in frei:
            if rc[j] < abstand[j]:
                abstand[j] = rc[j]
    return tour, konstruktion_K(n)


def zufallstour(n: int, us: UStream):
    """(Tour, K = 1): eine gleichverteilte Permutation aus dem Strom."""
    return [int(c) for c in us.random_order(1, n)[0]], 1


def laenge(D, tour) -> float:
    s, prev = 0.0, tour[-1]
    for c in tour:
        s += D[prev][c]
        prev = c
    return s


def startstaedte(n: int, us: UStream, anzahl: int | None = None):
    """Reihenfolge der Startstädte: eine gleichverteilte Permutation der n Orte (jeder Ort einmal)."""
    p = [int(c) for c in us.random_order(1, n)[0]]
    return p if anzahl is None else p[:anzahl]


def mehrfachstart(D, art: str, k: int, us: UStream):
    """Beste von k Touren (Nächster Nachbar oder Farthest Insertion) mit verschiedenen Startorten (höchstens n); Rückgabe (beste Tour, Länge, K, Zahl der Starts).
    Mit mehr als n Touren ändert sich nichts mehr, K zählt nur die gerechneten Starts."""
    n = len(D)
    bau = naechster_nachbar if art == "nn" else farthest_insertion
    best, bl, kk = None, 1e300, 0
    starts = startstaedte(n, us, min(k, n))
    for s in starts:
        t, kc = bau(D, s)
        kk += kc
        lg = laenge(D, t)
        if lg < bl:
            best, bl = t, lg
    return best, bl, kk, len(starts)


def verlauf_mehrfach(D, art: str, us: UStream):
    """Alle n Starts einmal rechnen und die Folge (K, beste Länge bis dahin) liefern: Grundlage für jedes Budget k = 1, 2, ... (Stufen über n bleiben gleich)."""
    n = len(D)
    bau = naechster_nachbar if art == "nn" else farthest_insertion
    best, bl, kk, folge = None, 1e300, 0, []
    for s in startstaedte(n, us):
        t, kc = bau(D, s)
        kk += kc
        lg = laenge(D, t)
        if lg < bl:
            best, bl = t, lg
        folge.append((kk, bl, list(best)))
    return folge


def np_laenge(D, tour) -> float:
    t = np.asarray(tour)
    return float(np.asarray(D)[t, np.roll(t, -1)].sum())
