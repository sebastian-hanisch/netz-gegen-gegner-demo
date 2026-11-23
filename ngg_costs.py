"""Gesamtkosten und Break-even (eigene Fassung, Plan Z2): Training E des Netzes plus Einsatz je Instanz gegen Einstellen e des Gegners plus Einsatz je Instanz, bei **gleicher mittlerer Lücke** q.

C_N(N) = E + N c_N,  C_G(N) = e + N c_G(q),  N* = ceil((E - e) / (c_G(q) - c_N)), nie bei c_G(q) <= c_N.
c_G(q) kommt aus der Gütekurve des Gegners (mittlere Lücke gegen Budget), **ln-linear zwischen den gemessenen Stützstellen** und nie über den gemessenen Bereich hinaus fortgesetzt.
Zweiter Weg (Fassung der Meta-Ebene-Demo): der Gegner darf je Instanz beta'(N) = c_N + (E - e) / N ausgeben; N* ist die kleinste Zahl Instanzen, ab der er damit die Lücke q nicht mehr erreicht.
Dritter Weg: Suche über N auf einem Gitter. Zeit ist kein Befund."""

import math

import numpy as np


def monotonisieren(stuetz):
    """Stützstellen [(Budget, Lücke)] aufsteigend nach Budget mit laufendem Minimum der Lücke (ein Gegner mit größerem Budget kann das kleinere nachspielen)."""
    s = sorted((float(b), float(q)) for b, q in stuetz)
    out, best = [], float("inf")
    for b, q in s:
        best = min(best, q)
        out.append((b, best))
    return out


def luecke_bei(budget: float, stuetz) -> float:
    """Mittlere Lücke bei `budget`, ln-linear zwischen den Stützstellen; unter der ersten Stützstelle deren Wert, über der letzten ebenfalls (der Aufrufer prüft den Bereich mit `im_bereich`)."""
    if budget <= stuetz[0][0]:
        return stuetz[0][1]
    for (b0, q0), (b1, q1) in zip(stuetz, stuetz[1:]):
        if budget <= b1:
            t = (math.log(budget) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return q0 + t * (q1 - q0)
    return stuetz[-1][1]


def im_bereich(budget: float, stuetz) -> bool:
    return stuetz[0][0] <= budget <= stuetz[-1][0]


def budget_fuer_luecke(q: float, stuetz) -> dict:
    """Kleinstes Budget, mit dem der Gegner die Lücke q erreicht: {"budget", "status"}; status `ok`, `schon_am_anfang` (schon die kleinste Stützstelle ist nicht schlechter: Budget = kleinste Stützstelle)
    oder `nicht_erreicht` (q liegt unter der kleinsten gemessenen Lücke: nicht extrapoliert, Budget None)."""
    if q >= stuetz[0][1]:
        return {"budget": stuetz[0][0], "status": "schon_am_anfang"}
    if q < stuetz[-1][1] - 1e-12:
        return {"budget": None, "status": "nicht_erreicht"}
    for (b0, q0), (b1, q1) in zip(stuetz, stuetz[1:]):
        if q1 - 1e-12 <= q <= q0:
            if q0 == q1:
                return {"budget": b0, "status": "ok"}
            t = (q0 - q) / (q0 - q1)
            return {"budget": math.exp(math.log(b0) + t * (math.log(b1) - math.log(b0))), "status": "ok"}
    return {"budget": None, "status": "nicht_erreicht"}


def break_even(E: float, e: float, c_netz: float, c_gegner) -> int | None:
    """Kleinste Zahl Instanzen N, ab der das Netz nicht teurer ist als der Gegner; None = nie (c_gegner <= c_netz, oder kein c_gegner)."""
    if c_gegner is None:
        return None
    ersparnis = c_gegner - c_netz
    if ersparnis <= 1e-9:
        return None
    return max(1, math.ceil((E - e) / ersparnis - 1e-9))


def kosten_netz(N, E: float, c_netz: float):
    return E + np.asarray(N, dtype=np.float64) * c_netz


def kosten_gegner(N, e: float, c_gegner: float):
    return e + np.asarray(N, dtype=np.float64) * c_gegner


def beta_strich(N: float, E: float, e: float, c_netz: float) -> float:
    """Budget je Instanz, das der Gegner bei N Instanzen ausgeben darf, damit sein Gesamtaufwand dem des Netzes gleicht."""
    return c_netz + (E - e) / N


def break_even_beta(E: float, e: float, c_netz: float, stuetz, q_netz: float, n_max: int = 10 ** 9):
    """Zweiter Weg: kleinste Zahl Instanzen, ab der der Gegner mit beta'(N) die Lücke q_netz nicht mehr erreicht (Netz nicht schlechter), per Halbierung; None = nie oder nicht bestimmbar."""
    if E - e <= 0:
        return None

    def netz_nicht_schlechter(N):
        beta = beta_strich(N, E, e, c_netz)
        if beta < stuetz[0][0]:
            return True                                         # unter der kleinsten gemessenen Stützstelle kann der Gegner nicht mehr zeigen, dass er q erreicht
        return luecke_bei(beta, stuetz) >= q_netz - 1e-12

    if netz_nicht_schlechter(1):
        return 1
    if not netz_nicht_schlechter(n_max):
        return None
    lo, hi = 1, n_max
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if netz_nicht_schlechter(mid):
            hi = mid
        else:
            lo = mid
    return hi


def break_even_gitter(E: float, e: float, c_netz: float, c_gegner: float, gitter):
    """Dritter Weg: erste Zahl Instanzen auf dem Gitter, bei der das Netz insgesamt nicht teurer ist; None, wenn auf dem Gitter nirgends."""
    for N in gitter:
        if E + N * c_netz <= e + N * c_gegner + 1e-9:
            return int(N)
    return None


def klasse_nstern(nstern: int | None) -> str:
    """Wort zur Zahl: sofort (<= 10^3), erst nach vielen Instanzen (bis 10^6), praktisch nie in dieser Größe (> 10^6), nie."""
    import ngg_constants as C

    if nstern is None:
        return "nie"
    if nstern <= C.N_STERN_SOFORT:
        return "sofort"
    if nstern <= C.N_STERN_VIELE:
        return "erst nach vielen Instanzen"
    return "praktisch nie in dieser Größe"


def einstellkosten(raster_groesse: int, instanzen: int, laeufe: int, budget: float) -> float:
    """Kandidatenbewertungen der Abstimmung eines Gegners für ein Budget: Einstellungen x Abstimmungsinstanzen x Läufe x Budget."""
    return float(raster_groesse) * instanzen * laeufe * budget
