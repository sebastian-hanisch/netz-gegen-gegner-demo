"""Experimente E0 bis E5: Lesen der eingefrorenen Tabellen, Live-Rechnung mit Obergrenze, Vergleich des Netzes mit den Gegnern in K und O, Gesamtkosten.

Die Netze liegen als Tabelle vor (`ngg_netz.json`, aus dem Export von Stück 3); die Gegner sind eigene Umsetzungen (`ngg_search`). Die Live-Rechnung benutzt **denselben Code und dieselben Zufalls-Seeds**
wie die Messung: auf denselben Instanzen und Zufalls-Seeds kommt dieselbe Zahl heraus wie in der Tabelle (Test). Obergrenze je Klick: `C.LIVE_GRENZE` Kandidatenbewertungen (`cap_live`)."""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

import ngg_constants as C
import ngg_construct as CO
import ngg_costs as K
import ngg_import as IM
import ngg_moves as MV
import ngg_scenario as S
import ngg_search as SR
import ngg_stats as ST
from ngg_count import budget_K
from ngg_rngvec import UStream

DATEI = Path(__file__).resolve().parent / "ngg_frozen.json"
GEGNER_CODE = {"neustart": 0, "ils": 1, "anneal": 2}
KONTROLL_CODE = {"nn": 0, "fi": 1, "zufall": 2}
KPS = [budget_K(C.N, k) for k in C.K_STUFEN]
SCHEMA = "ngg-frozen-1"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Instanzen
# ---------------------------------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=512)
def instanz(familie: str, i: int):
    """(Kontext, Abstandsliste, Punkte) der Instanz Zufalls-Seed i (Testinstanzen 0 bis 29; ab VAL_OFFSET die Abstimmungsinstanzen der Familie `gleich`)."""
    if familie == C.FAMILIE_HAND:
        punkte = [tuple(float(c) for c in p) for p in C.HAND_PUNKTE]
        D = S.distance_matrix(punkte)
    else:
        punkte, D = S.make_instance(familie, C.N, i)
    return MV.Kontext(np.array(D)), D, punkte


def familie_index(familie: str) -> int:
    return C.FAMILIEN.index(familie)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Lauf eines Gegners (gemeinsamer Weg für Messung und App)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def gegner_seed(fi: int, i: int, s: int, gegner: str) -> int:
    return S.derive(C.ZWECK_GEGNER, fi, i, s, GEGNER_CODE[gegner])


def lauf_gegner(ctx, Dl, fi: int, i: int, s: int, gegner: str, raster: dict | None, ks, tuned: bool) -> dict:
    """{k: (Länge, Tour)} der Variante `gegner` (Standard oder eingestellt) für die Touren k in `ks` auf der Instanz (Familie fi, Zufalls-Seed i) mit dem Zufalls-Seed s der Läufe.
    Eingestellt heißt: je Budget die in der Abstimmung gewählte Einstellung (`raster`: Eintrag der Tabelle `raster[gegner]`); Budgets mit derselben Wahl teilen sich einen Lauf."""
    seed = gegner_seed(fi, i, s, gegner)
    std = C.STANDARD[gegner]
    if not tuned:
        res = SR.run_gegner(ctx, Dl, gegner, std, seed, [budget_K(C.N, k) for k in ks])
        return {k: res[budget_K(C.N, k)] for k in ks}
    out = {}
    for idx in sorted({raster["gewaehlt"][C.K_STUFEN.index(k)] for k in ks}):
        js = [k for k in ks if raster["gewaehlt"][C.K_STUFEN.index(k)] == idx]
        einst = raster["einstellungen"][idx]
        res = SR.run_gegner(ctx, Dl, gegner, {**std, **einst}, seed, [budget_K(C.N, k) for k in js])
        for k in js:
            out[k] = res[budget_K(C.N, k)]
    return out


def kontrollen_instanz(ctx, Dl, opt: float, fi: int, i: int, seeds: int) -> dict:
    """Kontrollgegner einer Instanz: Mehrfachstart-Verläufe von Nächster Nachbar und Farthest Insertion (je Zufalls-Seed), Zufallstour (je Zufalls-Seed) mit und ohne Verbesserung, Einzelstart ab Ort 0
    und bester von allen n Starts, je mit der Lücke vor und nach der Verbesserung (2-opt + Or-opt bis zum Lokalminimum) und den Kandidatenbewertungen der Verbesserung."""
    n = len(Dl)
    ks = C.K_STUFEN
    erg = {}
    for art in ("nn", "fi"):
        je_k = {k: [] for k in ks}
        for s in range(seeds):
            folge = CO.verlauf_mehrfach(Dl, art, UStream(S.derive(C.ZWECK_KONTROLLE, fi, i, s, KONTROLL_CODE[art])))
            for k in ks:
                je_k[k].append(100.0 * (folge[min(k, n) - 1][1] - opt) / opt)
        erg[f"{art}_mehrfach"] = {str(k): [round(v, 4) for v in je_k[k]] for k in ks}

    def _verb(tour):
        r = SR.durchlauf(ctx, np.array(tour))
        return r["laenge"], r["ev"], r["zuege"]

    zuf, nach, evs = [], [], []
    for s in range(seeds):
        t, _ = CO.zufallstour(n, UStream(S.derive(C.ZWECK_KONTROLLE, fi, i, s, KONTROLL_CODE["zufall"])))
        zuf.append(100.0 * (CO.laenge(Dl, t) - opt) / opt)
        lg, ev, _ = _verb(t)
        nach.append(100.0 * (lg - opt) / opt)
        evs.append(ev)
    erg["zufall"] = {"gap": [round(v, 4) for v in zuf], "nach": [round(v, 4) for v in nach], "ev": evs}
    for art, bau in (("nn", CO.naechster_nachbar), ("fi", CO.farthest_insertion)):
        t, _ = bau(Dl, 0)
        lg, ev, zg = _verb(t)
        beste = min((bau(Dl, s)[0] for s in range(n)), key=lambda tt: CO.laenge(Dl, tt))
        lg2, ev2, zg2 = _verb(beste)
        erg[art] = {"gap": round(100.0 * (CO.laenge(Dl, t) - opt) / opt, 4), "nach": round(100.0 * (lg - opt) / opt, 4), "ev": ev, "zuege": zg}
        erg[art + "_n"] = {"gap": round(100.0 * (CO.laenge(Dl, beste) - opt) / opt, 4), "nach": round(100.0 * (lg2 - opt) / opt, 4), "ev": ev2, "zuege": zg2}
    return erg


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Eingefrorene Tabellen
# ---------------------------------------------------------------------------------------------------------------------------------------------
_FROZEN: dict = {}


def lade_frozen(pfad: Path | None = None) -> dict:
    p = pfad or DATEI
    key = str(p)
    if key not in _FROZEN:
        with open(p, encoding="utf8") as f:
            d = json.load(f)
        if d["kopf"]["schema"] != SCHEMA:
            raise ValueError("falsches Schema der Messung")
        _FROZEN[key] = d
    return _FROZEN[key]


VARIANTEN_STD = ("neustart_std", "ils_std", "anneal_std")
VARIANTEN_TUNED = ("neustart_tuned", "ils_tuned", "anneal_tuned")


def variante_name(v: str) -> str:
    if v in C.KONTROLL_NAMEN:
        return C.KONTROLL_NAMEN[v]
    g, art = v.rsplit("_", 1)
    return f"{C.GEGNER_NAMEN[g]} ({'eingestellt' if art == 'tuned' else 'Standard'})"


def gap_gegner(fr: dict, fam: str, variante: str, k: int) -> np.ndarray:
    """Lücken (Prozent) der Variante bei k Touren: Feld (Zufalls-Seeds, Instanzen)."""
    if variante in C.KONTROLLEN:
        return np.array([x[variante][str(k)] for x in fr["kontrolle"][fam]], dtype=np.float64).T
    return np.asarray(fr["gegner"][fam][variante][str(k)], dtype=np.float64)


def gap_je_instanz(fr: dict, fam: str, variante: str, k: int) -> np.ndarray:
    """Mittel über die Zufalls-Seeds je Instanz (30 Werte)."""
    return gap_gegner(fr, fam, variante, k).mean(axis=0)


def kurve_instanzen(fr: dict, fam: str, variante: str) -> np.ndarray:
    """Matrix (Budgetstufen, Instanzen) der mittleren Lücke je Instanz."""
    return np.array([gap_je_instanz(fr, fam, variante, k) for k in C.K_STUFEN])


def kurve(fr: dict, fam: str, variante: str):
    """Stützstellen [(Budget K, mittlere Lücke)] der Variante (Mittel über Zufalls-Seeds und Instanzen), monoton."""
    return K.monotonisieren([(budget_K(C.N, k), float(gap_gegner(fr, fam, variante, k).mean())) for k in C.K_STUFEN])


def varianten_liste(einstellung: str) -> list[str]:
    """Verfahren der Zelle für die Wahl der Einstellung: Standard, eingestellt oder beide, dazu die zwei Kontrollgegner."""
    if einstellung == "standard":
        return list(VARIANTEN_STD) + list(C.KONTROLLEN)
    if einstellung == "tuned":
        return list(VARIANTEN_TUNED) + list(C.KONTROLLEN)
    return list(VARIANTEN_STD) + list(VARIANTEN_TUNED) + list(C.KONTROLLEN)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Netz-Seite
# ---------------------------------------------------------------------------------------------------------------------------------------------
def netz_modus_fuer(k: int) -> str:
    return "greedy" if k == 1 else "sampling"


def netz_punkt(netz: str, fam: str, modus: str, k: int = 1, tab: dict | None = None):
    """Netz in der Zelle: {"inst" (30 Werte, Mittel über Gewichts-Seeds), "mittel", "K", "O", "seeds" (5, 30)} oder None (nicht gemessen)."""
    z = IM.zelle(netz, fam, modus, k, tab)
    if z is None or not z.get("gap"):
        return None
    g = np.asarray(z["gap"], dtype=np.float64)
    return {"inst": g.mean(axis=0), "mittel": float(g.mean()), "K": float(np.mean(z["K"])), "O": float(np.mean(z["O"])), "seeds": g, "k": z["k"]}


def netz_kurve(netz: str, fam: str, tab: dict | None = None):
    """Netz-Punkte für die Budgetachse: [(Beschriftung, K, O, mittlere Lücke)] für Greedy, Sampling k = 2 bis 128 und Mehrfachstart; fehlende Zellen entfallen."""
    out = []
    for k in C.K_STUFEN:
        p = netz_punkt(netz, fam, netz_modus_fuer(k), k, tab)
        if p:
            out.append((("Greedy" if k == 1 else f"Sampling {k}"), p["K"], p["O"], p["mittel"]))
    p = netz_punkt(netz, fam, "mehrfach", 20, tab)
    if p:
        out.append(("Mehrfachstart", p["K"], p["O"], p["mittel"]))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# E2: Netz gegen Gegner in K und O
# ---------------------------------------------------------------------------------------------------------------------------------------------
def interp_ln(ks_x, werte: np.ndarray, x: float):
    """ln-lineare Interpolation einer Matrix (Stützstellen, Instanzen) bei x (ohne Fortsetzung über den Bereich: Rand wird gehalten); gibt (Werte, über_der_Obergrenze) zurück."""
    xs = np.asarray(ks_x, dtype=np.float64)
    if x >= xs[-1]:
        return werte[-1], bool(x > xs[-1] + 1e-9)
    if x <= xs[0]:
        return werte[0], False
    j = int(np.searchsorted(xs, x, side="right") - 1)
    t = (math.log(x) - math.log(xs[j])) / (math.log(xs[j + 1]) - math.log(xs[j]))
    return werte[j] + t * (werte[j + 1] - werte[j]), False


def _vergleiche(v_gap: dict, netz_inst: np.ndarray, seed: int = C.ZWECK_BOOT) -> dict:
    """Je Verfahren der gepaarte Vergleich gegen das Netz: {name: {"mittel", "v", "lo", "hi", "klasse"}} (v = Gegner minus Netz)."""
    out = {}
    for name, g in v_gap.items():
        r = ST.vergleich(g, netz_inst, seed)
        r["mittel"] = float(np.mean(g))
        out[name] = r
    return out


def budget_vergleich(fr: dict, netz: str, fam: str, k: int, einstellung: str, tab: dict | None = None):
    """Vergleich des Netzes mit allen Verfahren der Zelle bei k Touren in K und in O. Rückgabe None, wenn das Netz in der Zelle nicht gemessen ist. Felder: netz, K, O, k, methoden {Variante: Vergleich in K},
    best (Variante mit der kleinsten mittleren Lücke unter den **drei Gegnern der gewählten Einstellung**, ohne die Kontrollgegner; `best_kontrolle`: die bessere der beiden Kontrollen), in K und in O; O-Werte mit `obergrenze` (der Gegner bekommt höchstens das Budget der Messung)."""
    p = netz_punkt(netz, fam, netz_modus_fuer(k), k, tab)
    if p is None:
        return None
    varianten = varianten_liste(einstellung)
    gaps_k = {v: gap_je_instanz(fr, fam, v, k) for v in varianten}
    methoden = _vergleiche({v: g for v, g in gaps_k.items()}, p["inst"])
    gegner_v = [v for v in varianten if v not in C.KONTROLLEN]
    best = min(gegner_v, key=lambda v: methoden[v]["mittel"])
    best_k = min(C.KONTROLLEN, key=lambda v: methoden[v]["mittel"])
    # O: der Gegner bekommt K_g = O_netz / 8 Kandidatenbewertungen (an den Stützstellen ln-linear interpoliert, am Rand gehalten)
    k_g = p["O"] / C.OPS_JE_KANDIDAT
    kx = [budget_K(C.N, kk) for kk in C.K_STUFEN]
    gaps_o, ober = {}, False
    for v in varianten:
        g, o = interp_ln(kx, kurve_instanzen(fr, fam, v), k_g)
        gaps_o[v] = g
        ober = ober or o
    methoden_o = _vergleiche(gaps_o, p["inst"])
    best_o = min(gegner_v, key=lambda v: methoden_o[v]["mittel"])
    best_k_o = min(C.KONTROLLEN, key=lambda v: methoden_o[v]["mittel"])
    return {"best_kontrolle": best_k, "best_kontrolle_o": best_k_o, "netz": p, "k": k, "K": p["K"], "O": p["O"], "k_gegner_o": k_g, "obergrenze": ober, "methoden": methoden, "best": best, "methoden_o": methoden_o, "best_o": best_o,
            "gaps_k": gaps_k, "gaps_o": gaps_o}


def zaehle_familien(fr: dict, netz: str, k: int, einstellung: str, tab: dict | None = None) -> dict:
    """In wie vielen der 3 Familien schlägt das Netz den besten Gegner in K und in O? {"z_K", "z_O", "familien": {fam: Vergleich}, "gemessen": Zahl der Familien mit Netzwert}."""
    z_k = z_o = gemessen = 0
    fams = {}
    for fam in C.FAMILIEN:
        r = budget_vergleich(fr, netz, fam, k, einstellung, tab)
        fams[fam] = r
        if r is None:
            continue
        gemessen += 1
        z_k += r["methoden"][r["best"]]["klasse"] == "netz"
        z_o += r["methoden_o"][r["best_o"]]["klasse"] == "netz"
    return {"z_K": int(z_k), "z_O": int(z_o), "familien": fams, "gemessen": gemessen}


def kipppunkt(fr: dict, netz: str, fam: str, einstellung: str, tab: dict | None = None):
    """Erste Budgetstufe aus {2, 3, 4, 6, 8}, bei der ein Gegner das Netz schlägt (Klasse `gegner` gegen den besten Gegner in K); None, wenn keine."""
    for k in (2, 3, 4, 6, 8):
        r = budget_vergleich(fr, netz, fam, k, einstellung, tab)
        if r is not None and r["methoden"][r["best"]]["klasse"] == "gegner":
            return k
    return None


def rangtest(fr: dict, netz: str, fam: str, k: int, einstellung: str, tab: dict | None = None):
    """Friedman über Netz und alle Verfahren der Zelle, Wilcoxon gepaart mit Niveau nach Bonferroni (Netz gegen jedes der Verfahren der gewählten Einstellung, Kontrollen eingeschlossen)."""
    r = budget_vergleich(fr, netz, fam, k, einstellung, tab)
    if r is None:
        return None
    namen = ["Netz"] + list(r["gaps_k"])
    M = np.column_stack([r["netz"]["inst"]] + [r["gaps_k"][v] for v in r["gaps_k"]])
    fri = ST.friedman(M)
    anz = len(r["gaps_k"])
    w = []
    for v, g in r["gaps_k"].items():
        res = ST.wilcoxon_exakt(g - r["netz"]["inst"])
        w.append((v, res["p"], res["p_min"]))
    return {"friedman": fri, "wilcoxon": w, "alpha_bonf": ST.bonferroni(C.ALPHA, anz), "namen": namen, "m": M.shape[0]}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# E1: Einstellung
# ---------------------------------------------------------------------------------------------------------------------------------------------
def einstellung_wirkung(fr: dict, gegner: str, fam: str, k: int) -> dict:
    """Standard gegen eingestellt auf den Testinstanzen bei k Touren: Mittel, gepaarter Unterschied d = Standard - eingestellt je Instanz mit Intervall, identisch (alle Läufe gleich)."""
    a = gap_gegner(fr, fam, f"{gegner}_std", k)
    b = gap_gegner(fr, fam, f"{gegner}_tuned", k)
    d = (a - b).mean(axis=0)
    ci = ST.bootstrap_ci(d)
    r = fr["raster"][gegner]
    return {"a": float(a.mean()), "b": float(b.mean()), "d": float(d.mean()), "lo": ci[0] if ci else None, "hi": ci[1] if ci else None, "m": a.shape[1],
            "identisch": bool(np.max(np.abs(a - b)) < 1e-9), "r": len(r["einstellungen"]), "m_t": r["instanzen"],
            "e_f": K.einstellkosten(len(r["einstellungen"]), r["instanzen"], r["laeufe"], budget_K(C.N, k)), "gewaehlt": r["einstellungen"][r["gewaehlt"][C.K_STUFEN.index(k)]]}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# E4: Gesamtkosten
# ---------------------------------------------------------------------------------------------------------------------------------------------
def gesamtkosten(fr: dict, netz: str, modus: str, k: int, gegner_var: str, einstell_mit: bool, fam: str = "gleich", tab: dict | None = None):
    """Break-even in K und in O für `netz` im Modus (greedy, sampling mit k, mehrfach) gegen die Variante `gegner_var` bei gleicher mittlerer Lücke auf `fam`. Rückgabe None, wenn der Modus nicht gemessen ist."""
    p = netz_punkt(netz, fam, modus, k if modus == "sampling" else 1, tab)
    if p is None:
        return None
    tr = IM.training(netz, tab)
    E = float(tr["kandidatenbewertungen"])
    E_O = float(tr["touren"]) * 3.0 * float(tr["operationen_vorwaerts_je_tour"])
    stuetz = kurve(fr, fam, gegner_var)
    q = p["mittel"]
    bf = K.budget_fuer_luecke(q, stuetz)
    c_g = bf["budget"]
    r = len(fr["raster"][gegner_var.rsplit("_", 1)[0]]["einstellungen"]) if gegner_var in VARIANTEN_TUNED else 0
    ra = fr["raster"][gegner_var.rsplit("_", 1)[0]] if r else None
    e_g = K.einstellkosten(r, ra["instanzen"], ra["laeufe"], c_g) if (r and einstell_mit and c_g is not None) else 0.0
    c_n, o_n = p["K"], p["O"]
    nstar = K.break_even(E, e_g, c_n, c_g)
    o_g = None if c_g is None else C.OPS_JE_KANDIDAT * c_g
    nstar_o = K.break_even(E_O, C.OPS_JE_KANDIDAT * e_g, o_n, o_g)
    nstar_beta = K.break_even_beta(E, e_g, c_n, stuetz, q) if (c_g is not None and nstar is not None) else None
    return {"p": p, "E": E, "E_O": E_O, "stuetz": stuetz, "q": q, "budget": bf, "c_g": c_g, "o_g": o_g, "e_g": e_g, "c_n": c_n, "o_n": o_n, "nstar": nstar, "nstar_o": nstar_o, "nstar_beta": nstar_beta,
            "q_min": stuetz[-1][1], "raster_groesse": r}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Live-Rechnung mit Obergrenze
# ---------------------------------------------------------------------------------------------------------------------------------------------
def live_cost(k: int, anzahl_varianten: int, instanzen: int, seeds: int) -> int:
    """Kandidatenbewertungen eines Live-Klicks: k Konstruktionen je Variante, Instanz und Zufalls-Seed (Annealing und Neustart-Verfahren rechnen je ein Budget)."""
    return budget_K(C.N, k) * anzahl_varianten * instanzen * seeds


def cap_live(k: int, anzahl_varianten: int, instanzen: int, seeds: int, grenze: int = C.LIVE_GRENZE, min_instanzen: int = C.MIN_INSTANZEN):
    """Begrenzt Zufalls-Seeds, dann Instanzen, bis `live_cost` unter der Grenze liegt (Seeds mindestens 1, Instanzen mindestens `min_instanzen`). Rückgabe (Instanzen, Seeds, Kosten, begrenzt, Meldung)."""
    i0, s0 = instanzen, seeds
    while live_cost(k, anzahl_varianten, instanzen, seeds) > grenze and seeds > 1:
        seeds -= 1
    while live_cost(k, anzahl_varianten, instanzen, seeds) > grenze and instanzen > min_instanzen:
        instanzen -= 1
    kosten = live_cost(k, anzahl_varianten, instanzen, seeds)
    begrenzt = (instanzen, seeds) != (i0, s0)
    meldung = ""
    if begrenzt:
        meldung = f"Begrenzt auf {instanzen} Instanzen und {seeds} Zufalls-Seeds (statt {i0} und {s0}), damit höchstens {C.LIVE_GRENZE:,} Kandidatenbewertungen je Klick anfallen.".replace(",", " ")
    return instanzen, seeds, kosten, begrenzt, meldung


def live_gegner(fam: str, inst: int, seeds: int, gegner: str, k: int, tuned: bool, fr: dict) -> np.ndarray:
    """Live: Lücken (Zufalls-Seeds, Instanzen) von `gegner` bei k Touren auf den Testinstanzen 0 bis inst - 1 mit den Zufalls-Seeds 0 bis seeds - 1 (wie die Messung)."""
    fi = familie_index(fam)
    opt = fr["wahrheit"][fam]
    out = np.zeros((seeds, inst))
    for i in range(inst):
        ctx, Dl, _ = instanz(fam, i)
        for s in range(seeds):
            res = lauf_gegner(ctx, Dl, fi, i, s, gegner, fr["raster"][gegner], [k], tuned)
            out[s, i] = 100.0 * (res[k][0] - opt[i]) / opt[i]
    return out


def live_verlauf(fam: str, i: int, seeds: int, fr: dict, varianten=("neustart_std", "neustart_tuned", "ils_std", "ils_tuned", "anneal_std", "anneal_tuned")) -> dict:
    """Live (E0): je Variante und Kontrollpunkt k die Lücken über die Zufalls-Seeds und die Tour des ersten Zufalls-Seeds. {variante: {k: {"gap": [..], "tour": [..]}}}."""
    fi = familie_index(fam)
    ctx, Dl, _ = instanz(fam, i)
    opt = fr["wahrheit"][fam][i]
    out = {}
    for v in varianten:
        g, art = v.rsplit("_", 1)
        je_k = {k: {"gap": [], "tour": None, "laenge": None} for k in C.K_STUFEN}
        for s in range(seeds):
            res = lauf_gegner(ctx, Dl, fi, i, s, g, fr["raster"][g], list(C.K_STUFEN), art == "tuned")
            for k in C.K_STUFEN:
                je_k[k]["gap"].append(100.0 * (res[k][0] - opt) / opt)
                if s == 0:
                    je_k[k]["tour"], je_k[k]["laenge"] = res[k][1], res[k][0]
        out[v] = je_k
    return out


def live_kontrolle(fam: str, m: int, fr: dict) -> list:
    """Live (E3): die Kontrollgegner auf den Testinstanzen 0 bis m - 1 mit einem Zufalls-Seed (Zufallstour, Starts, Verbesserung)."""
    fi = familie_index(fam)
    return [kontrollen_instanz(instanz(fam, i)[0], instanz(fam, i)[1], fr["wahrheit"][fam][i], fi, i, 1) for i in range(m)]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Handbeispiel (5 Orte, von Hand nachrechenbar)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def hand_zahlen() -> dict:
    """Die Zahlen des Handbeispiels aus den Umsetzungen der App: Nächster Nachbar, Farthest Insertion, Optimum, Zufallstour im Mittel, ein 2-opt-Zug, M(5)."""
    from ngg_count import kandidaten_M
    from ngg_exact import held_karp_tour

    ctx, Dl, punkte = instanz(C.FAMILIE_HAND, 0)
    n = 5
    nn, k_nn = CO.naechster_nachbar(Dl, 0)
    fi, k_fi = CO.farthest_insertion(Dl, 0)
    opt, tour_opt = held_karp_tour(ctx.D)
    paar = [Dl[i][j] for i in range(n) for j in range(i + 1, n)]
    zufall = n * sum(paar) / len(paar)
    d = MV.deltas(ctx, np.array(nn), 0, ctx.zm.m2)
    return {"punkte": punkte, "nn": nn, "nn_laenge": CO.laenge(Dl, nn), "k_nn": k_nn, "fi": fi, "fi_laenge": CO.laenge(Dl, fi), "k_fi": k_fi, "opt": opt, "opt_tour": tour_opt,
            "zufall_mittel": zufall, "delta_0_2": float(d[0]), "M": kandidaten_M(n), "kandidaten_2opt": ctx.zm.m2,
            "luecke_nn": 100.0 * (CO.laenge(Dl, nn) - opt) / opt}
