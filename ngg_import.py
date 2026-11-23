"""Netz-Tabellen aus dem Export von Stück 3 (`data/rbe_ngg_export.json`, Schema `ngg_export_v1`, zwei Exporte in `exporte`): prüfen, auf Lücken umrechnen, als `ngg_netz.json` ablegen und lesen.

Stück 6 trainiert und rechnet kein Netz. Die Längen der Netze liegen als Tabelle vor (fünf Gewichts-Zufalls-Seeds x 30 Instanzen je Familie); die Instanzen sind dieselben wie hier
(`instanz_hash` wird gegen `ngg_scenario.make_instance` geprüft, sonst bricht die Übernahme ab). Fehlt eine Zelle oder ein Modus, steht „nicht gemessen“."""

import hashlib
import json
from pathlib import Path

import numpy as np

import ngg_constants as C
import ngg_scenario as S

DATEI = Path(__file__).resolve().parent / "ngg_netz.json"
SCHEMA = "ngg-netz-1"
SCHEMA_EXPORT = "ngg_export_v1"
SAMPLING_K = (2, 3, 4, 6, 8, 32, 128)


def instanz_hash(punkte) -> str:
    """sha256 über die auf 12 Stellen formatierten Koordinaten des 1000er-Quadrats, `x,y;x,y;...` (Format des Exports)."""
    return hashlib.sha256(";".join(f"{x:.12f},{y:.12f}" for x, y in punkte).encode()).hexdigest()


def pruefe_export(ex: dict) -> None:
    """Schema, Zellen, Instanzzahl und `instanz_hash` gegen die erzeugten Instanzen; wirft ValueError."""
    if ex.get("schema") != SCHEMA_EXPORT:
        raise ValueError("falsches Schema")
    if ex["netz"] not in C.EXPORT_NETZ:
        raise ValueError("unbekanntes Netz")
    for z in ex["zellen"]:
        if z["familie"] not in C.FAMILIEN or z["n"] != C.N or z["zweck"] != C.ZWECK_INSTANZ:
            raise ValueError(f"Zelle {z['familie']}: Familie, n oder Zweck passen nicht")
        if list(z["indizes"]) != list(range(C.N_TEST)):
            raise ValueError("die Instanzen sind nicht Zufalls-Seed 0 bis 29")
        for i, h in zip(z["indizes"], z["instanz_hash"]):
            punkte, _ = S.make_instance(z["familie"], z["n"], i)
            if instanz_hash(punkte) != h:
                raise ValueError(f"instanz_hash {z['familie']} {i} passt nicht zu ngg_scenario")


def _gap(laengen, opt):
    lg = np.asarray(laengen, dtype=np.float64)
    return np.round(100.0 * (lg - np.asarray(opt)[None, :]) / np.asarray(opt)[None, :], 4).tolist()


def extrahiere(datei: dict) -> dict:
    """Aus der Exportdatei (zwei Exporte) die Tabelle `ngg-netz-1`: je Netz das Training und je Familie die Lücken (Prozent, Gewichts-Seeds x Instanzen) mit K und O je Modus."""
    netze = {}
    for ex in datei["exporte"]:
        pruefe_export(ex)
        key = C.EXPORT_NETZ[ex["netz"]]
        zellen = {}
        for z in ex["zellen"]:
            opt = z["optimum"]
            m = z["modi"]
            modi = {}
            if "greedy" in m:
                g = m["greedy"]
                modi["greedy"] = {"k": 1, "K": g["kosten_K"], "O": g["kosten_O"], "gap": _gap(g["laengen"], opt)}
            if "sampling" in m:
                for ks, s in m["sampling"].items():
                    modi[f"sampling_{ks}"] = {"k": int(ks), "K": s["kosten_K"], "O": s["kosten_O"], "gap": _gap(s["laengen"], opt)}
            if "mehrfach_n" in m:
                s = m["mehrfach_n"]
                modi["mehrfach"] = {"k": s["k"], "K": s["kosten_K"], "O": s["kosten_O"], "gap": _gap(s["laengen"], opt)}
            if "mehrfach_n_verbessert" in m:
                s = m["mehrfach_n_verbessert"]
                modi["mehrfach_verbessert"] = {"k": s["k"], "K": np.round(np.asarray(s["kosten_K"], dtype=np.float64), 1).tolist(),
                                               "O": np.round(np.asarray(s["kosten_O"], dtype=np.float64), 1).tolist(), "gap": _gap(s["laengen"], opt)}
            zellen[z["familie"]] = {"optimum": [round(float(o), 6) for o in opt], "instanz_hash": list(z["instanz_hash"]), "modi": modi}
        netze[key] = {"training": ex["training"], "zellen": zellen}
    return {"schema": SCHEMA, "quelle": "rechnen-beim-einsatz-demo/data/rbe_ngg_export.json (Schema ngg_export_v1, Stück 3)", "netze": netze}


_CACHE: dict = {}


def lade_netz(pfad: Path | None = None) -> dict:
    """Die Netz-Tabelle (zwischengespeichert)."""
    p = pfad or DATEI
    key = str(p)
    if key not in _CACHE:
        with open(p, encoding="utf8") as f:
            d = json.load(f)
        if d.get("schema") != SCHEMA:
            raise ValueError("falsches Schema der Netz-Tabelle")
        _CACHE[key] = d
    return _CACHE[key]


def modus_name(modus: str, k: int = 1) -> str:
    """Schlüssel in `modi`: greedy, sampling_<k> (k = 2, 3, 4, 6, 8, 32, 128), mehrfach."""
    if modus == "greedy" or (modus == "sampling" and k == 1):
        return "greedy"
    if modus == "sampling":
        return f"sampling_{k}"
    return modus


def zelle(netz: str, familie: str, modus: str, k: int = 1, tab: dict | None = None):
    """Eintrag {"k", "K", "O", "gap"} der Zelle oder None („nicht gemessen“)."""
    t = tab or lade_netz()
    try:
        return t["netze"][netz]["zellen"][familie]["modi"][modus_name(modus, k)]
    except KeyError:
        return None


def gap_je_instanz(netz: str, familie: str, modus: str, k: int = 1, tab: dict | None = None):
    """Mittel der Lücke über die Gewichts-Seeds je Instanz (30 Werte) oder None."""
    z = zelle(netz, familie, modus, k, tab)
    return None if z is None else np.asarray(z["gap"], dtype=np.float64).mean(axis=0)


def training(netz: str, tab: dict | None = None) -> dict:
    """Training des Netzes aus dem Export: Parameter, Schritte, Batch, Touren, Kandidatenbewertungen (Vorwärtsanteil), Operationen je Tour."""
    return (tab or lade_netz())["netze"][netz]["training"]
