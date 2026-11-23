"""Erzeugt die eingefrorene Messung `ngg_frozen.json` (Schema `ngg-frozen-1`) in Stufen; jede Stufe schreibt ihr Ergebnis nach `tools/_zwischen/<stufe>.json` und setzt fort, wenn es da ist.

Aufruf (Wurzelordner der Demo, Test-venv, ein Prozess, `OMP_NUM_THREADS=1`):
    python tools/ngg_make_frozen.py --stage wahrheit|abstimmen|gegner|kontrolle|referenz|alle     # `alle` rechnet die Stufen der Reihe nach und baut die Datei
    python tools/ngg_make_frozen.py --check                                                       # rechnet einen Ausschnitt neu und vergleicht als Band (Plan Z5)
    python tools/ngg_make_frozen.py --stage zusammenbauen

Größe (Plan Z4): Wahrheit 90 Held-Karp-Längen (30 Testinstanzen je Familie, n = 20) und 20 Abstimmungsinstanzen; Abstimmung je Gegner (Raster aus `ngg_constants.RASTER`, 20 Instanzen, 3 Läufe je Einstellung,
je Budget getrennt); Gegner: 3 Familien x 8 Budgets x 8 Varianten x 10 Zufalls-Seeds x 30 Instanzen; Kontrollgegner mit und ohne Verbesserung; eine Referenzzeile für 300 gleichverteilte Instanzen."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ngg_constants as C  # noqa: E402
import ngg_exact as EX  # noqa: E402
import ngg_experiments as X  # noqa: E402
import ngg_moves as MV  # noqa: E402
import ngg_scenario as S  # noqa: E402
import ngg_tune as T  # noqa: E402
from ngg_experiments import kontrollen_instanz  # noqa: E402

ZW = ROOT / "tools" / "_zwischen"
ZW.mkdir(parents=True, exist_ok=True)
AUSGABE = ROOT / "ngg_frozen.json"
KPS = [190 * k for k in C.K_STUFEN]
GEGNER_CODE = {"neustart": 0, "ils": 1, "anneal": 2}
KONTROLL_CODE = {"nn": 0, "fi": 1, "zufall": 2}
TRUTH_300 = ROOT.parent / "rechnen-beim-einsatz-demo" / "rbe_truth.json"


def _laden(name):
    p = ZW / f"{name}.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def _speichern(name, obj):
    (ZW / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")


def kontext(familie, i):
    """(Kontext, Abstandsliste) der Testinstanz i bzw. Abstimmungsinstanz (familie None: gleich, Zufalls-Seed VAL_OFFSET + i)."""
    _, D = S.make_instance(familie or "gleich", C.N, i if familie else C.VAL_OFFSET + i)
    return MV.Kontext(np.array(D)), D


def stufe_wahrheit():
    out = _laden("wahrheit")
    if out:
        return out
    t0 = time.time()
    out = {"test": {}, "abstimmung": []}
    for fam in C.FAMILIEN:
        out["test"][fam] = [round(float(EX.held_karp(np.array(S.make_instance(fam, C.N, i)[1]))), 6) for i in range(C.N_TEST)]
    out["abstimmung"] = [round(float(EX.held_karp(np.array(S.make_instance("gleich", C.N, C.VAL_OFFSET + i)[1]))), 6) for i in range(C.N_TUNE)]
    out["sekunden"] = round(time.time() - t0, 1)
    _speichern("wahrheit", out)
    print("wahrheit", out["sekunden"], "s", flush=True)
    return out


def stufe_abstimmen(wahrheit):
    out = _laden("abstimmen")
    if out:
        return out
    t0 = time.time()
    ctxs, Dls = zip(*(kontext(None, i) for i in range(C.N_TUNE)))
    out = {}
    for g in C.GEGNER:
        tg = time.time()
        liste = T.einstellungen(g)
        gaps = T.abstimmen(g, ctxs, Dls, wahrheit["abstimmung"], KPS, C.TUNE_LAEUFE, lambda i, r, g=g: S.derive(C.ZWECK_ABSTIMMEN, GEGNER_CODE[g], i, r))
        mittel = gaps.mean(axis=(2, 3))                            # (Einstellungen, Budgets)
        std = T.standard_index(g)
        gewaehlt = [T.waehle(mittel[:, j], std) for j in range(len(KPS))]
        tote = T.tote_achsen(liste, gaps)
        out[g] = {
            "achsen": {a: list(v) for a, v in C.RASTER[g].items()},
            "einstellungen": liste, "standard": std,
            "mittel": np.round(mittel, 4).tolist(),                # [Einstellung][Budget k-Stufe]
            "streuung": np.round(gaps.std(axis=(2, 3)), 4).tolist(),
            "gewaehlt": gewaehlt, "tote_achsen": tote,
            "instanzen": C.N_TUNE, "laeufe": C.TUNE_LAEUFE, "sekunden": round(time.time() - tg, 1),
        }
        print("abstimmen", g, len(liste), "Einstellungen", out[g]["sekunden"], "s; gewählt", gewaehlt, "tot:", [a for a, v in tote.items() if v["tot"]], flush=True)
    out["sekunden"] = round(time.time() - t0, 1)
    _speichern("abstimmen", out)
    return out


def stufe_gegner(wahrheit, abst):
    out = _laden("gegner")
    if out:
        return out
    t0 = time.time()
    out = {}
    anzahl_k = len(KPS)
    for fi, fam in enumerate(C.FAMILIEN):
        opt = wahrheit["test"][fam]
        daten = {f"{g}_{art}": np.zeros((anzahl_k, C.GEGNER_SEEDS, C.N_TEST)) for g in C.GEGNER for art in ("std", "tuned")}
        for i in range(C.N_TEST):
            ctx, Dl, _ = X.instanz(fam, i)
            for s in range(C.GEGNER_SEEDS):
                for g in C.GEGNER:
                    for tuned in (False, True):
                        res = X.lauf_gegner(ctx, Dl, fi, i, s, g, abst[g], list(C.K_STUFEN), tuned)
                        for j, k in enumerate(C.K_STUFEN):
                            daten[f"{g}_{'tuned' if tuned else 'std'}"][j, s, i] = 100.0 * (res[k][0] - opt[i]) / opt[i]
            if i % 5 == 4:
                print("gegner", fam, i + 1, "/", C.N_TEST, round(time.time() - t0), "s", flush=True)
        out[fam] = {v: {str(C.K_STUFEN[j]): np.round(a[j], 4).tolist() for j in range(anzahl_k)} for v, a in daten.items()}
    out["sekunden"] = round(time.time() - t0, 1)
    _speichern("gegner", out)
    return out


def stufe_kontrolle(wahrheit):
    out = _laden("kontrolle")
    if out:
        return out
    t0 = time.time()
    out = {}
    for fi, fam in enumerate(C.FAMILIEN):
        liste = []
        for i in range(C.N_TEST):
            ctx, Dl = kontext(fam, i)
            liste.append(kontrollen_instanz(ctx, Dl, wahrheit["test"][fam][i], fi, i, C.GEGNER_SEEDS))
        out[fam] = liste
        print("kontrolle", fam, round(time.time() - t0), "s", flush=True)
    out["sekunden"] = round(time.time() - t0, 1)
    _speichern("kontrolle", out)
    return out


def stufe_referenz(wahrheit):
    """300 gleichverteilte Instanzen (Zufalls-Seed 0 bis 299): Konstruktionen mit und ohne Verbesserung gegen die exakten Längen aus Stück 3 (`rbe_truth.json`, Einheitsquadrat, mal 1000)."""
    out = _laden("referenz")
    if out:
        return out
    t0 = time.time()
    wahr = np.array(json.loads(TRUTH_300.read_text(encoding="utf8"))["n20_test"]) * C.SEITE
    abw = float(np.max(np.abs(wahr[: C.N_TEST] - np.array(wahrheit["test"]["gleich"])) / wahr[: C.N_TEST]))
    zeilen = []
    for i in range(len(wahr)):
        ctx, Dl = kontext("gleich", i)
        zeilen.append(kontrollen_instanz(ctx, Dl, float(wahr[i]), 0, i, 1))
    out = {"instanzen": len(wahr), "abweichung_wahrheit_30": abw, "zeilen": zeilen, "sekunden": round(time.time() - t0, 1)}
    _speichern("referenz", out)
    print("referenz", out["sekunden"], "s, Abweichung zu eigenem Held-Karp (30):", abw, flush=True)
    return out


def zusammenbauen(wahrheit, abst, geg, kon, ref):
    kopf = {
        "schema": "ngg-frozen-1", "n": C.N, "familien": list(C.FAMILIEN), "testinstanzen": C.N_TEST, "abstimmungsinstanzen": C.N_TUNE, "abstimmung_laeufe": C.TUNE_LAEUFE,
        "gegner_seeds": C.GEGNER_SEEDS, "budgets_k": list(C.K_STUFEN), "budgets_K": KPS, "referenz_instanzen": ref["instanzen"],
        "sekunden": {"wahrheit": wahrheit["sekunden"], "abstimmen": abst["sekunden"], "gegner": geg["sekunden"], "kontrolle": kon["sekunden"], "referenz": ref["sekunden"]},
        "python": sys.version.split()[0], "numpy": np.__version__,
    }
    raster = {g: abst[g] for g in C.GEGNER}
    obj = {"kopf": kopf, "wahrheit": wahrheit["test"], "wahrheit_abstimmung": wahrheit["abstimmung"], "raster": raster,
           "gegner": {f: geg[f] for f in C.FAMILIEN}, "kontrolle": {f: kon[f] for f in C.FAMILIEN}, "referenz": ref["zeilen"]}
    AUSGABE.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf8", newline="\n")
    print("geschrieben:", AUSGABE.name, round(AUSGABE.stat().st_size / 1e6, 2), "MB")


def pruefe_band() -> int:
    """Rechnet 3 Instanzen je Familie x 3 Zufalls-Seeds x {2-opt-Neustart, Annealing} bei k = 8 und 32 neu und vergleicht das Mittel mit der Datei (Band 0,5 Prozentpunkte)."""
    obj = json.loads(AUSGABE.read_text(encoding="utf8"))
    fehler = 0
    for fi, fam in enumerate(C.FAMILIEN):
        for g in ("neustart", "anneal"):
            alt, neu = [], []
            for i in range(3):
                ctx, Dl, _ = X.instanz(fam, i)
                opt = obj["wahrheit"][fam][i]
                for s in range(3):
                    res = X.lauf_gegner(ctx, Dl, fi, i, s, g, obj["raster"][g], [8, 32], False)
                    for k in (8, 32):
                        neu.append(100.0 * (res[k][0] - opt) / opt)
                        alt.append(obj["gegner"][fam][f"{g}_std"][str(k)][s][i])
            d = abs(float(np.mean(neu)) - float(np.mean(alt)))
            print(fam, g, "Differenz der Mittel", round(d, 4))
            fehler += d > 0.5
    return int(fehler)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="alle")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return pruefe_band()
    w = stufe_wahrheit()
    if a.stage == "wahrheit":
        return 0
    ab = stufe_abstimmen(w)
    if a.stage == "abstimmen":
        return 0
    if a.stage in ("gegner", "alle", "zusammenbauen"):
        g = stufe_gegner(w, ab)
    if a.stage == "gegner":
        return 0
    k = stufe_kontrolle(w)
    if a.stage == "kontrolle":
        return 0
    r = stufe_referenz(w)
    if a.stage == "referenz":
        return 0
    zusammenbauen(w, ab, g, k, r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
