"""Statistik des Vergleichs (eigene Umsetzung, `scipy` nur als Gegenprobe in den Tests): Lücke, gepaarte Differenz, Bootstrap-Intervall (SplitMix64), Klasse nach Marken,
Friedman-Test mit Gleichstandskorrektur, Wilcoxon-Vorzeichenrang-Test (exakt über die Verteilung der Rangsumme), Bonferroni, Wilson-Intervall.

Vorzeichen: der gepaarte Unterschied ist **Gegner minus Netz** je Instanz in Prozentpunkten (positiv: das Netz ist besser), wie `g_i(Gegner) - g_i(Netz)` der Formel der App."""

import math
from functools import lru_cache

import numpy as np

import ngg_constants as C
from ngg_rngblock import uniform_block


def gap(laenge, referenz):
    """Lücke in Prozent über dem Referenzwert (Zahl oder Array)."""
    return 100.0 * (np.asarray(laenge, dtype=np.float64) - referenz) / referenz


def paired_diff(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a und b brauchen gleich viele Werte")
    return a - b


@lru_cache(maxsize=16)
def _boot_index(seed: int, m: int, ziehungen: int) -> np.ndarray:
    return (uniform_block(seed, 0, ziehungen * m) * m).astype(np.int32).reshape(ziehungen, m)


def bootstrap_ci(werte, seed: int = C.ZWECK_BOOT, ziehungen: int = C.BOOTSTRAP_ZIEHUNGEN):
    """95-%-Intervall des Mittels (Perzentile 2,5 und 97,5 von `ziehungen` Ziehungen mit Zurücklegen, Zufall aus SplitMix64); None bei weniger als zwei Werten."""
    x = np.asarray(werte, dtype=np.float64)
    m = len(x)
    if m < 2:
        return None
    mittel = x[_boot_index(seed, m, ziehungen)].mean(axis=1)
    return float(np.percentile(mittel, 2.5)), float(np.percentile(mittel, 97.5))


def klasse(v: float, lo: float | None, hi: float | None) -> str:
    """Klasse des Unterschieds Gegner minus Netz (Prozentpunkte): `netz` (>= 0,25, Intervall ohne 0), `gegner` (<= -0,25, Intervall ohne 0), `gleich` (|v| < 0,10 oder Intervall mit 0),
    sonst `klein` (zwischen den Marken, mit Intervall ohne 0)."""
    if lo is None or hi is None:
        return "gleich"
    ohne_null = lo > 0 or hi < 0
    if abs(v) < C.MARKE_GLEICH or not ohne_null:
        return "gleich"
    if abs(v) >= C.MARKE_KLAR:
        return "netz" if v > 0 else "gegner"
    return "klein"


def vergleich(gap_gegner, gap_netz, seed: int = C.ZWECK_BOOT) -> dict:
    """Gepaarter Vergleich über Instanzen: v = Mittel(Gegner - Netz), Intervall, Klasse, Zahl m; ohne Intervall (m < 2) sind lo, hi None und die Klasse `gleich`."""
    d = paired_diff(gap_gegner, gap_netz)
    m = len(d)
    v = float(d.mean()) if m else 0.0
    ci = bootstrap_ci(d, seed)
    lo, hi = (ci if ci is not None else (None, None))
    return {"v": v, "lo": lo, "hi": hi, "klasse": klasse(v, lo, hi), "m": m}


# --- Verteilungen ----------------------------------------------------------------------------------------------------------------------------
def _gamma_q(a: float, x: float) -> float:
    """Regularisierte obere unvollständige Gammafunktion Q(a, x) (Reihe für x < a + 1, sonst Kettenbruch)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap, summe, delta = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            summe += delta
            if abs(delta) < abs(summe) * 1e-16:
                break
        return 1.0 - summe * math.exp(-x + a * math.log(x) - gln)
    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Überlebensfunktion der Chi-Quadrat-Verteilung: P(X >= x)."""
    return _gamma_q(df / 2.0, x / 2.0)


def raenge(zeile) -> np.ndarray:
    """Ränge einer Zeile (1 = kleinster Wert), Gleichstand mit dem mittleren Rang."""
    z = np.asarray(zeile, dtype=np.float64)
    ordnung = np.argsort(z, kind="stable")
    r = np.empty(len(z))
    i = 0
    while i < len(z):
        j = i
        while j + 1 < len(z) and z[ordnung[j + 1]] == z[ordnung[i]]:
            j += 1
        r[ordnung[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def friedman(M) -> dict:
    """Friedman-Test über b Blöcke (Zeilen, Instanzen) und k Verfahren (Spalten): Q mit Gleichstandskorrektur, p-Wert (Chi-Quadrat, k - 1 Freiheitsgrade), Rangsummen, Zahl der Blöcke."""
    M = np.asarray(M, dtype=np.float64)
    b, k = M.shape
    R = np.array([raenge(z) for z in M])
    summen = R.sum(axis=0)
    q = 12.0 / (b * k * (k + 1)) * float((summen ** 2).sum()) - 3.0 * b * (k + 1)
    korr = 0.0
    for z in M:
        _, anz = np.unique(z, return_counts=True)
        korr += float((anz ** 3 - anz).sum())
    c = 1.0 - korr / (b * (k ** 3 - k))
    if c <= 0:
        return {"Q": 0.0, "p": 1.0, "rangsummen": summen.tolist(), "b": b, "k": k}
    q = q / c
    return {"Q": float(q), "p": float(chi2_sf(q, k - 1)), "rangsummen": summen.tolist(), "b": b, "k": k}


def wilcoxon_exakt(diff) -> dict:
    """Wilcoxon-Vorzeichenrang-Test, zweiseitig, **exakt** über die Verteilung der Rangsumme bei zufälligen Vorzeichen (bei Gleichstand der Beträge mit den mittleren Rängen, bedingte Verteilung);
    Differenzen gleich 0 entfallen. Rückgabe: W_plus, W_minus, m (Zahl der Paare ohne 0), p; kleinster erreichbarer p-Wert `p_min = 2 / 2^m` (m = 0: p = 1)."""
    d = np.asarray(diff, dtype=np.float64)
    d = d[d != 0.0]
    m = len(d)
    if m == 0:
        return {"W_plus": 0.0, "W_minus": 0.0, "m": 0, "p": 1.0, "p_min": 1.0}
    r = raenge(np.abs(d))
    wp, wm = float(r[d > 0].sum()), float(r[d < 0].sum())
    r2 = np.rint(2.0 * r).astype(np.int64)                     # verdoppelte Ränge sind ganzzahlig
    gesamt = int(r2.sum())
    zaehl = np.zeros(gesamt + 1, dtype=np.float64)
    zaehl[0] = 1.0
    for x in r2:
        zaehl[x:] = zaehl[x:] + zaehl[: gesamt + 1 - x].copy()
    zaehl /= 2.0 ** m
    kleiner = int(round(2.0 * min(wp, wm)))
    p = float(min(1.0, 2.0 * zaehl[: kleiner + 1].sum()))
    return {"W_plus": wp, "W_minus": wm, "m": m, "p": p, "p_min": 2.0 / 2.0 ** m}


def bonferroni(alpha: float, m: int) -> float:
    """Niveau je Vergleich bei m Vergleichen."""
    return alpha / m


def wilson(k: int, n: int, z: float = 1.959963984540054):
    """Wilson-Intervall (95 %) für den Anteil k / n in Prozent."""
    p = k / n
    zen = (p + z * z / (2 * n)) / (1 + z * z / n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100.0 * (zen - rad), 100.0 * (zen + rad)
