"""Zugmenge der lokalen Suche: 2-opt und Or-opt (Segmente der Länge 1 bis 3), Delta nach der Kantenformel, Anwenden, Nachbarlisten (eigene Umsetzung, Q7).

Die Zugliste hat M(n) = n (11 n - 35) / 2 **verschiedene** Züge (Q2): zuerst alle 2-opt-Züge (Positionen i < j, j - i >= 2, nicht (0, n - 1)), dann Or-opt je Länge L = 1, 2, 3, je Anfangsposition i
des Segments, je Zielkante r (die n - L - 1 Kanten des Restkreises außer der Schließkante des Segments) und, bei L >= 2, je Richtung (vorwärts, rückwärts; L = 1 nur einmal).
Alle Deltas einer Tour werden mit numpy vektorisiert gerechnet, die Zählung K (eine bewertete Stelle der Liste = 1) geschieht in `ngg_search`, wie eine Suche, die die Liste der Reihe nach bewertet.

Nachbarliste (klassisch, beschränkt die Zugmenge): ein Zug gehört zur Liste der Kandidaten, wenn mindestens eine hinzugefügte Kante (2-opt: beide neuen Kanten; Or-opt: die beiden Kanten, die das
Segment an die Zielkante anschließen) einen Ort mit einem seiner `liste` nächsten Nachbarn verbindet (Rang symmetrisch: das Minimum beider Richtungen). Nur diese Züge werden bewertet und gezählt."""

from functools import lru_cache

import numpy as np

from ngg_count import kandidaten_M


def tour_length(D, t) -> float:
    """Länge der Rundtour t (numpy-Matrix D, Tour als Folge von Orten)."""
    t = np.asarray(t)
    return float(D[t, np.roll(t, -1)].sum())


@lru_cache(maxsize=16)
def zugmenge(n: int) -> "Zugmenge":
    return Zugmenge(n)


class Zugmenge:
    """Positionsfelder aller M(n) Züge für Touren der Länge n >= 5."""

    def __init__(self, n: int):
        if n < 5:
            raise ValueError("die Zugmenge braucht mindestens 5 Orte")
        self.n = n
        i2 = [i for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]
        j2 = [j for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]
        self.i2 = np.array(i2, dtype=np.int64)
        self.j2 = np.array(j2, dtype=np.int64)
        self.i2n = self.i2 + 1
        self.j2n = (self.j2 + 1) % n
        self.m2 = len(i2)
        laenge, start, ziel, rueck = [], [], [], []
        for L in (1, 2, 3):
            for i in range(n):
                for r in range(n - L - 1):
                    for rv in ((0,) if L == 1 else (0, 1)):
                        laenge.append(L)
                        start.append(i)
                        ziel.append(r)
                        rueck.append(rv)
        self.laenge = np.array(laenge, dtype=np.int64)
        self.start = np.array(start, dtype=np.int64)
        self.ziel = np.array(ziel, dtype=np.int64)
        self.rueck = np.array(rueck, dtype=bool)
        L, i, r = self.laenge, self.start, self.ziel
        self.p = (i - 1) % n
        self.s1 = i
        self.sl = (i + L - 1) % n
        self.q = (i + L) % n
        self.u = (i + L + r) % n
        self.v = (i + L + r + 1) % n
        self.mo = len(laenge)
        self.M = self.m2 + self.mo
        if self.M != kandidaten_M(n):
            raise AssertionError("Zugmenge hat nicht M(n) Züge")

    def beschreibe(self, idx: int) -> tuple:
        """('2opt', i, j) oder ('or', Länge, i, r, rückwärts) des Zugs Nummer idx der Liste."""
        if idx < self.m2:
            return ("2opt", int(self.i2[idx]), int(self.j2[idx]))
        k = idx - self.m2
        return ("or", int(self.laenge[k]), int(self.start[k]), int(self.ziel[k]), bool(self.rueck[k]))


class Kontext:
    """Eine Instanz für die Suche: Abstandsmatrix, Zugmenge, Schwelle für „verbessert“ (relativ), Rangtabelle für die Nachbarliste, Maßstab s (mittlerer Abstand zum nächsten Nachbarn)."""

    def __init__(self, D):
        self.D = np.asarray(D, dtype=np.float64)
        self.n = self.D.shape[0]
        self.zm = zugmenge(self.n)
        self.eps = 1e-10 * float(self.D.max())
        d = self.D.copy()
        np.fill_diagonal(d, np.inf)
        ordnung = np.argsort(d, axis=1, kind="stable")
        rang = np.zeros((self.n, self.n), dtype=np.int64)
        zeile = np.arange(self.n)[:, None]
        rang[zeile, ordnung[:, : self.n - 1]] = np.arange(1, self.n)[None, :]
        np.fill_diagonal(rang, self.n)
        self.Rs = np.minimum(rang, rang.T)
        self.s = float(d.min(axis=1).mean())


def deltas(ctx: Kontext, t, lo: int, hi: int, mit_rang: bool = False):
    """Deltas (Länge nach dem Zug minus Länge vorher) der Züge lo bis hi - 1 der Liste für die Tour t; mit `mit_rang` zusätzlich der kleinste Nachbarrang der hinzugefügten Kanten."""
    zm, D, Rs = ctx.zm, ctx.D, ctx.Rs
    t = np.asarray(t)
    m2 = zm.m2
    teile_d, teile_r = [], []
    if lo < m2:
        h = min(hi, m2)
        a, b, c, e = t[zm.i2[lo:h]], t[zm.i2n[lo:h]], t[zm.j2[lo:h]], t[zm.j2n[lo:h]]
        teile_d.append(D[a, c] + D[b, e] - D[a, b] - D[c, e])
        if mit_rang:
            teile_r.append(np.minimum(Rs[a, c], Rs[b, e]))
    if hi > m2:
        l0, h0 = max(lo, m2) - m2, hi - m2
        p, s1, sl, q = t[zm.p[l0:h0]], t[zm.s1[l0:h0]], t[zm.sl[l0:h0]], t[zm.q[l0:h0]]
        u, v = t[zm.u[l0:h0]], t[zm.v[l0:h0]]
        rv = zm.rueck[l0:h0]
        x, y = np.where(rv, sl, s1), np.where(rv, s1, sl)
        teile_d.append(D[p, q] - D[p, s1] - D[sl, q] - D[u, v] + D[u, x] + D[y, v])
        if mit_rang:
            teile_r.append(np.minimum(Rs[u, x], Rs[y, v]))
    delta = teile_d[0] if len(teile_d) == 1 else np.concatenate(teile_d)
    if not mit_rang:
        return delta
    rang = teile_r[0] if len(teile_r) == 1 else np.concatenate(teile_r)
    return delta, rang


def apply_move(ctx: Kontext, t, idx: int) -> np.ndarray:
    """Neue Tour nach dem Zug Nummer idx (die alte bleibt unverändert)."""
    zm, n = ctx.zm, ctx.n
    t = np.asarray(t)
    if idx < zm.m2:
        i, j = int(zm.i2[idx]), int(zm.j2[idx])
        neu = t.copy()
        neu[i + 1 : j + 1] = t[i + 1 : j + 1][::-1]
        return neu
    k = idx - zm.m2
    L, i, r, rv = int(zm.laenge[k]), int(zm.start[k]), int(zm.ziel[k]), bool(zm.rueck[k])
    seg = t[(i + np.arange(L)) % n]
    rest = t[(i + L + np.arange(n - L)) % n]          # von q bis p
    if rv:
        seg = seg[::-1]
    return np.concatenate([rest[: r + 1], seg, rest[r + 1 :]])


def ist_permutation(t, n: int) -> bool:
    t = np.asarray(t)
    return t.shape == (n,) and bool(np.array_equal(np.sort(t), np.arange(n)))


def ist_lokalminimum_unabhaengig(D, t, eps: float | None = None) -> bool:
    """Zweiter Rechenweg (Orakel): kein 2-opt- und kein Or-opt-Zug verkürzt die Tour, jeder Zug durch Neubau der Tour und volle Neuberechnung der Länge bewertet (reines Python, langsam)."""
    D = np.asarray(D, dtype=np.float64)
    t = [int(c) for c in t]
    n = len(t)
    eps = 1e-10 * float(D.max()) if eps is None else eps

    def lang(tt):
        return sum(D[tt[a], tt[(a + 1) % n]] for a in range(n))

    base = lang(t)
    for i in range(n):                                   # 2-opt: Segment i+1..j umkehren
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if lang(t[: i + 1] + t[i + 1 : j + 1][::-1] + t[j + 1 :]) < base - eps:
                return False
    for L in (1, 2, 3):                                  # Or-opt: Segment herausnehmen, an jeder Kante des Rests einfügen
        for i in range(n):
            seg = [t[(i + a) % n] for a in range(L)]
            rest = [t[(i + L + a) % n] for a in range(n - L)]
            for e in range(len(rest) - 1):               # Kanten (rest[e], rest[e+1]); die Schließkante (rest[-1], rest[0]) ist der Ausgangszustand
                for s in (seg, seg[::-1]):
                    if lang(rest[: e + 1] + s + rest[e + 1 :]) < base - eps:
                        return False
    return True
