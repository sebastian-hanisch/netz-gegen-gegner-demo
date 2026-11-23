"""Die Gegner: lokale Suche in Durchläufen, 2-opt mit Neustarts, Or-opt mit Iterated Local Search, Simulated Annealing (eigene Umsetzungen, Q7).

**Zählung.** Jede bewertete Stelle der Zugliste ist eine Kandidatenbewertung (K = 1), eine Konstruktion kostet n (n - 1) / 2, eine Zufallstour 1, ein Kick 1; jeder Lauf bucht sein Budget
**vollständig** (ein Schritt, der nicht mehr bezahlt werden kann, wird nicht ausgeführt; der Rest gilt als verbraucht). Die Wertung ist die einer Suche, die die Zugliste der Reihe nach bewertet; numpy rechnet die Deltas einer Tour auf
einmal, gezählt wird nur bis zum ersten verbessernden Zug (erste Verbesserung).

**Abstieg (`durchlauf`).** Wie die klassische Umsetzung der Linie (2-opt-Durchläufe vor Or-opt, der Durchlauf geht hinter dem angenommenen Zug weiter, Stück 3): das ist der starke Gegner; ein Abstieg, der
nach jedem Zug die Liste von vorn beginnt, wäre als Gegner ein Strohmann (Stück 3, 54,9 statt 4,2 % bei 512 K). Die letzte Runde ohne Verbesserung ist die Prüfrunde und bewertet alle M(n) Züge (oder nur die der
Nachbarliste).

Gleichstand und Zufall: Zufall nur aus einem `UStream` (SplitMix64), kein numpy.random. Alle Funktionen sind deterministisch für denselben Zufalls-Seed."""

import math

import numpy as np

import ngg_constants as C
from ngg_construct import (
    farthest_insertion,
    naechster_nachbar,
    startstaedte,
    zufallstour,
)
from ngg_construct import laenge as laenge_liste
from ngg_moves import Kontext, apply_move, deltas, tour_length
from ngg_rngvec import UStream


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Abstieg
# ---------------------------------------------------------------------------------------------------------------------------------------------
def durchlauf(ctx: Kontext, t0, grenze: int | None = None, cb=None, oropt: bool = True, liste: int = 0) -> dict:
    """Verbesserung mit erster Verbesserung bis zum Lokalminimum.

    2-opt-Phase: die 2-opt-Züge werden der Reihe nach bewertet, der erste verbessernde wird angenommen, der Durchlauf geht hinter diesem Zug weiter (Deltas für die neue Tour neu gerechnet); wurde in einem
    Durchlauf ein Zug angenommen, folgt ein neuer Durchlauf von vorn, ein voller Durchlauf ohne Verbesserung beendet die Phase. Or-opt-Phase (nur mit `oropt`): die Or-opt-Züge von vorn; der erste
    verbessernde wird angenommen, danach beginnt die 2-opt-Phase wieder. Findet die Or-opt-Phase nichts, ist die Tour ein Lokalminimum der ganzen Zugmenge. Mit `liste > 0` werden nur Züge bewertet und gezählt,
    deren hinzugefügte Kante einen Ort mit einem seiner `liste` nächsten Nachbarn verbindet.

    `grenze`: höchstens so viele Kandidatenbewertungen; wird sie erreicht, bricht der Lauf ab (`abgebrochen`, `ev == grenze`). `cb(ev, tour, laenge)` wird nach jedem angenommenen Zug gerufen.
    Rückgabe: tour (numpy), laenge, zuege (angenommene Züge), ev (alle Kandidatenbewertungen), ev_pruef (Zahl der Züge der letzten Runde), lokalmin, abgebrochen."""
    zm = ctx.zm
    m2 = zm.m2
    m = zm.M if oropt else m2
    t = np.asarray(t0).copy()
    cur = tour_length(ctx.D, t)
    eps = ctx.eps
    mit_rang = liste > 0
    ev, zuege, p, phase, verbessert = 0, 0, 0, 0, False
    while True:
        von, bis = (p, m2) if phase == 0 else (m2, m)
        gefunden, kosten, rest = -1, 0, 0
        if von < bis:
            if mit_rang:
                delta, rang = deltas(ctx, t, von, bis, True)
                zul = rang <= liste
                kum = np.cumsum(zul)
                imp = zul & (delta < -eps)
                if imp.any():
                    gefunden = int(np.argmax(imp))
                    kosten = int(kum[gefunden])
                rest = int(kum[-1])
            else:
                delta = deltas(ctx, t, von, bis)
                imp = delta < -eps
                if imp.any():
                    gefunden = int(np.argmax(imp))
                    kosten = gefunden + 1
                rest = bis - von
        if gefunden >= 0:
            if grenze is not None and ev + kosten > grenze:
                return {"tour": t, "laenge": tour_length(ctx.D, t), "zuege": zuege, "ev": grenze, "ev_pruef": 0, "lokalmin": False, "abgebrochen": True}
            ev += kosten
            zuege += 1
            idx = von + gefunden
            cur += float(delta[gefunden])
            t = apply_move(ctx, t, idx)
            if cb is not None:
                cb(ev, t, cur)
            if phase == 0:
                p, verbessert = idx + 1, True
            else:
                phase, p, verbessert = 0, 0, False
            continue
        if grenze is not None and ev + rest > grenze:
            return {"tour": t, "laenge": tour_length(ctx.D, t), "zuege": zuege, "ev": grenze, "ev_pruef": 0, "lokalmin": False, "abgebrochen": True}
        ev += rest
        if phase == 1 or (phase == 0 and not oropt and not verbessert):
            pruef = pruefrunde_kosten(ctx, oropt, liste, t) if mit_rang else m
            return {"tour": t, "laenge": tour_length(ctx.D, t), "zuege": zuege, "ev": ev, "ev_pruef": pruef, "lokalmin": True, "abgebrochen": False}
        if phase == 0:
            if verbessert:
                p, verbessert = 0, False
            else:
                phase = 1


def pruefrunde_kosten(ctx: Kontext, oropt: bool = True, liste: int = 0, t=None) -> int:
    """Kandidatenbewertungen einer vollen Prüfrunde: M(n) (nur 2-opt: n (n - 3) / 2); mit Nachbarliste die Zahl der Züge der Liste für die Tour `t`."""
    zm = ctx.zm
    m = zm.M if oropt else zm.m2
    if liste <= 0:
        return m
    _, rang = deltas(ctx, np.arange(ctx.n) if t is None else t, 0, m, True)
    return int((rang <= liste).sum())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Verlauf: beste Länge und Tour an den Kontrollpunkten
# ---------------------------------------------------------------------------------------------------------------------------------------------
class Spur:
    """Hält die beste Tour; `ergebnis[c]` ist die beste Länge (Tour) unter den Ereignissen mit K <= c."""

    def __init__(self, kontrollpunkte):
        self.kps = sorted(kontrollpunkte)
        self.i = 0
        self.best = float("inf")
        self.tour = None
        self.ergebnis = {}

    def _flush(self, c):
        self.ergebnis[c] = (self.best, self.tour)

    def ereignis(self, k: int, laenge: float, tour) -> None:
        while self.i < len(self.kps) and self.kps[self.i] < k:
            self._flush(self.kps[self.i])
            self.i += 1
        if laenge < self.best:
            self.best = laenge
            self.tour = [int(c) for c in tour]

    def abschluss(self) -> dict:
        while self.i < len(self.kps):
            self._flush(self.kps[self.i])
            self.i += 1
        return dict(self.ergebnis)


def _exakt(ctx: Kontext, erg: dict) -> dict:
    """Längen der gemerkten Touren exakt neu rechnen (die Ereignisse addieren Deltas)."""
    return {c: ((tour_length(ctx.D, tr), tr) if tr is not None else (float("inf"), None)) for c, (b, tr) in erg.items()}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2-opt mit Neustarts
# ---------------------------------------------------------------------------------------------------------------------------------------------
def run_neustart(ctx: Kontext, Dl, budget: int, einst: dict, us: UStream, kps) -> dict:
    """Neustarts bis zum Verbrauch des Budgets: Startlösung (Zufallstour 1 K, Nächster Nachbar oder Farthest Insertion 190 K ab dem nächsten Ort einer Permutation der Orte), Abstieg bis zum
    Lokalminimum, neuer Start. Rückgabe {Kontrollpunkt: (Länge, Tour)} für alle Kontrollpunkte <= budget."""
    n = ctx.n
    spur = Spur([c for c in kps if c <= budget])
    oropt = einst["nachbarschaft"] == "2opt+oropt"
    liste = int(einst["liste"])
    start = einst["start"]
    reihe, pos = [], 0
    k = 0
    while k < budget:
        if start == "zufall":
            t, kc = zufallstour(n, us)
        else:
            if pos % n == 0:
                reihe = startstaedte(n, us)
            stadt = reihe[pos % n]
            pos += 1
            t, kc = naechster_nachbar(Dl, stadt) if start == "nn" else farthest_insertion(Dl, stadt)
        if k + kc > budget:
            k = budget
            break
        k += kc
        spur.ereignis(k, laenge_liste(Dl, t), t)
        k0 = k
        r = durchlauf(ctx, np.array(t), grenze=budget - k, cb=lambda ev, tt, cur: spur.ereignis(k0 + ev, cur, tt), oropt=oropt, liste=liste)
        k += r["ev"]
    return _exakt(ctx, spur.abschluss())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Or-opt + Iterated Local Search
# ---------------------------------------------------------------------------------------------------------------------------------------------
def kick(t, art: str, us: UStream):
    """Doppelbrücke: A B C D -> A C B D. `global`: drei Schnitte irgendwo in der Tour; `lokal`: drei Schnitte in einem Fenster von KICK_FENSTER Positionen ab einem zufälligen Ort. Verbraucht n Zahlen."""
    n = len(t)
    t = [int(c) for c in t]
    if art == "lokal":
        w = min(C.KICK_FENSTER, n)
        s = int(us.uniform(1)[0] * n)
        t = t[s:] + t[:s]
        cuts = sorted(int(c) + 1 for c in us.choice(1, w - 1, 3)[0])
    else:
        cuts = sorted(int(c) + 1 for c in us.choice(1, n - 1, 3)[0])
    a, b, c = cuts
    return t[:a] + t[b:c] + t[a:b] + t[c:]


def run_ils(ctx: Kontext, Dl, budget: int, einst: dict, us: UStream, kps) -> dict:
    """Iterated Local Search: Start (Nächster Nachbar oder Farthest Insertion ab Ort 0), Abstieg, dann Kick (1 K) + Abstieg, Annahme `besser` (nicht schlechter als die aktuelle Tour) oder `schwelle`
    (höchstens SCHWELLE_ILS über der besten Länge). Die Nachbarliste (`liste`) beschränkt die Züge der Abstiege."""
    spur = Spur([c for c in kps if c <= budget])
    liste = int(einst["liste"])
    bau = farthest_insertion if einst.get("start", "nn") == "fi" else naechster_nachbar
    t, kc = bau(Dl, 0)
    if kc > budget:
        return _exakt(ctx, spur.abschluss())
    k = kc
    spur.ereignis(k, laenge_liste(Dl, t), t)
    k0 = k
    r = durchlauf(ctx, np.array(t), grenze=budget - k, cb=lambda ev, tt, cur: spur.ereignis(k0 + ev, cur, tt), liste=liste)
    k += r["ev"]
    cur_t, cur_len, best_len = r["tour"], r["laenge"], r["laenge"]
    while k < budget:
        k += 1                                   # der Kick kostet 1
        if k >= budget:
            break
        t2 = kick(cur_t, einst["kick"], us)
        k0 = k
        r = durchlauf(ctx, np.array(t2), grenze=budget - k, cb=lambda ev, tt, cur: spur.ereignis(k0 + ev, cur, tt), liste=liste)
        k += r["ev"]
        if r["abgebrochen"]:
            break
        L2 = r["laenge"]
        grenzwert = cur_len + ctx.eps if einst.get("annahme", "besser") == "besser" else best_len * (1.0 + C.SCHWELLE_ILS)
        if L2 <= grenzwert:
            cur_t, cur_len = r["tour"], L2
        if L2 < best_len:
            best_len = L2
    return _exakt(ctx, spur.abschluss())


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Simulated Annealing
# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Listen:
    """Die Zugliste als Python-Listen für die Schleife des Annealings (Zugriff schneller als numpy-Skalare)."""

    def __init__(self, ctx: Kontext):
        zm = ctx.zm
        self.m2, self.mo = zm.m2, zm.mo
        self.i2, self.j2 = zm.i2.tolist(), zm.j2.tolist()
        self.L, self.i, self.r, self.rv = zm.laenge.tolist(), zm.start.tolist(), zm.ziel.tolist(), zm.rueck.tolist()


_LISTEN: dict = {}


def run_anneal(ctx: Kontext, Dl, budget: int, einst: dict, us: UStream):
    """Simulated Annealing mit Budget `budget`: Start (Nächster Nachbar oder Farthest Insertion ab Ort 0, n (n - 1) / 2 K), danach je Schritt eine Kandidatenbewertung: mit Wahrscheinlichkeit
    `oropt` ein gleichverteilter Or-opt-Zug, sonst ein gleichverteilter 2-opt-Zug; Metropolis-Annahme min(1, exp(-delta / T)), geometrische Abkühlung von T0 = t0 * s auf Tend = tend * s über alle
    Schritte (s: mittlerer Abstand zum nächsten Nachbarn). Rückgabe (beste Länge, beste Tour, K); ohne ausreichendes Budget für den Start (inf, None, budget)."""
    n = ctx.n
    bau = farthest_insertion if einst.get("start", "nn") == "fi" else naechster_nachbar
    t, kc = bau(Dl, 0)
    if kc > budget:
        return float("inf"), None, budget
    key = n
    if key not in _LISTEN:
        _LISTEN[key] = _Listen(ctx)
    Lz = _LISTEN[key]
    schritte = budget - kc
    cur_len = laenge_liste(Dl, t)
    best_len, best_t = cur_len, list(t)
    if schritte > 0:
        t0 = einst["t0"] * ctx.s
        tend = einst["tend"] * ctx.s
        faktor = (tend / t0) ** (1.0 / schritte) if schritte > 1 else 1.0
        T = t0
        pc = float(einst["oropt"])
        u = us.uniform((schritte, 3)).tolist()
        m2, mo = Lz.m2, Lz.mo
        i2, j2, Ls, Is, Rs_, Rv = Lz.i2, Lz.j2, Lz.L, Lz.i, Lz.r, Lz.rv
        exp = math.exp
        for s in range(schritte):
            ua, ub, uc = u[s]
            if ua < pc:
                idx = int(ub * mo)
                L, i, r, rv = Ls[idx], Is[idx], Rs_[idx], Rv[idx]
                p, s1, sl, q = t[(i - 1) % n], t[i], t[(i + L - 1) % n], t[(i + L) % n]
                uu, vv = t[(i + L + r) % n], t[(i + L + r + 1) % n]
                if rv:
                    delta = Dl[p][q] - Dl[p][s1] - Dl[sl][q] - Dl[uu][vv] + Dl[uu][sl] + Dl[s1][vv]
                else:
                    delta = Dl[p][q] - Dl[p][s1] - Dl[sl][q] - Dl[uu][vv] + Dl[uu][s1] + Dl[sl][vv]
                if delta <= 0.0 or uc < exp(-delta / T):
                    seg = [t[(i + a) % n] for a in range(L)]
                    rest = [t[(i + L + a) % n] for a in range(n - L)]
                    if rv:
                        seg.reverse()
                    t = rest[: r + 1] + seg + rest[r + 1:]
                    cur_len += delta
                    if cur_len < best_len - 1e-12:
                        best_len, best_t = cur_len, t[:]
            else:
                idx = int(ub * m2)
                i, j = i2[idx], j2[idx]
                a, b, c, e = t[i], t[i + 1], t[j], t[(j + 1) % n]
                delta = Dl[a][c] + Dl[b][e] - Dl[a][b] - Dl[c][e]
                if delta <= 0.0 or uc < exp(-delta / T):
                    t[i + 1: j + 1] = t[i + 1: j + 1][::-1]
                    cur_len += delta
                    if cur_len < best_len - 1e-12:
                        best_len, best_t = cur_len, t[:]
            T *= faktor
    return tour_length(ctx.D, np.array(best_t)), best_t, kc + schritte


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Eine Variante auf einer Instanz, alle Kontrollpunkte
# ---------------------------------------------------------------------------------------------------------------------------------------------
def run_gegner(ctx: Kontext, Dl, gegner: str, einst: dict, seed: int, kps) -> dict:
    """{Kontrollpunkt K: (beste Länge, Tour)} für `gegner` in {neustart, ils, anneal} mit der Einstellung `einst` und dem Zufalls-Seed `seed`.
    Neustart und ILS laufen einmal bis zum größten Kontrollpunkt (die Budgets sind verschachtelt); Annealing läuft je Budget neu (die Abkühlung hängt am Budget)."""
    kps = sorted(kps)
    us = UStream(seed)
    if gegner == "neustart":
        return run_neustart(ctx, Dl, kps[-1], einst, us, kps)
    if gegner == "ils":
        return run_ils(ctx, Dl, kps[-1], einst, us, kps)
    if gegner == "anneal":
        out = {}
        for c in kps:
            lg, tr, _ = run_anneal(ctx, Dl, c, einst, UStream(seed))
            out[c] = (lg, tr)
        return out
    raise ValueError(gegner)
