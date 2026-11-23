"""Abstimmung der Gegner (DEMO-PLAYBOOK §4: kein Strohmann): ein festes Raster je Gegner, getrennte Abstimmungsinstanzen, je Budget getrennt, Standard bleibt bei Unterschieden unter 0,10 Punkten.

Zweck: die Gegner stehen gegen das Netz nicht in Standardeinstellung, sondern mit der Einstellung, die auf **anderen** Instanzen (20 gleichverteilte, Zufalls-Seed ab 1000) am besten war.
Kosten der Abstimmung (Kandidatenbewertungen) stehen als eigener Posten (`einstellkosten`). `tote_achsen` meldet Rasterachsen, die auf keiner Abstimmungsinstanz etwas ändern."""

import itertools

import numpy as np

import ngg_constants as C
from ngg_search import run_gegner


def einstellungen(gegner: str) -> list[dict]:
    """Alle Einstellungen des Rasters (Kreuzprodukt der Achsen) in fester Reihenfolge; die Achsen in der Reihenfolge von `C.RASTER`."""
    achsen = C.RASTER[gegner]
    namen = list(achsen)
    return [dict(zip(namen, wert)) for wert in itertools.product(*(achsen[a] for a in namen))]


def standard_index(gegner: str) -> int:
    liste = einstellungen(gegner)
    std = C.STANDARD[gegner]
    for i, e in enumerate(liste):
        if all(e[k] == std[k] for k in e):
            return i
    raise ValueError("der Standard steht nicht im Raster")


def abstimmen(gegner: str, ctxs, Dls, optima, kps, laeufe: int, seed_fn, einst_liste=None) -> np.ndarray:
    """Lücken (Prozent) aller Einstellungen: Feld (Einstellungen, Kontrollpunkte, Instanzen, Läufe). `seed_fn(inst, lauf)` liefert den Zufalls-Seed (gleich für alle Einstellungen: gleiche Zufallszahlen)."""
    liste = einstellungen(gegner) if einst_liste is None else einst_liste
    out = np.zeros((len(liste), len(kps), len(ctxs), laeufe))
    for a, e in enumerate(liste):
        for i, (ctx, Dl) in enumerate(zip(ctxs, Dls)):
            for r in range(laeufe):
                res = run_gegner(ctx, Dl, gegner, e, seed_fn(i, r), kps)
                for j, c in enumerate(kps):
                    out[a, j, i, r] = 100.0 * (res[c][0] - optima[i]) / optima[i]
    return out


def waehle(mittel_je_einstellung, std_index: int, marke: float = C.MARKE_ABSTIMMUNG) -> int:
    """Index der gewählten Einstellung für ein Budget: die mit der kleinsten mittleren Lücke (bei Gleichstand der kleinste Index), wenn sie mindestens `marke` Punkte unter dem Standard liegt, sonst der Standard."""
    m = np.asarray(mittel_je_einstellung, dtype=np.float64)
    best = int(np.argmin(m))
    return best if m[std_index] - m[best] >= marke - 1e-12 else int(std_index)


def tote_achsen(liste: list[dict], gaps: np.ndarray, tol: float = 1e-9) -> dict:
    """Je Achse: Zahl der Paare von Einstellungen, die sich nur in dieser Achse unterscheiden, und Zahl der Paare mit **irgendeinem** unterschiedlichen Wert (über Budgets, Instanzen, Läufe).
    Eine Achse ist tot, wenn kein Paar sich unterscheidet. Rückgabe {Achse: {"paare", "verschieden", "tot"}}."""
    namen = list(liste[0])
    index = {tuple(e[a] for a in namen): i for i, e in enumerate(liste)}
    out = {}
    for ax in namen:
        werte = []
        for e in liste:
            if e[ax] not in werte:
                werte.append(e[ax])
        paare = verschieden = 0
        for e in liste:
            for w in werte[werte.index(e[ax]) + 1:]:
                schl = tuple(w if a == ax else e[a] for a in namen)
                i, j = index[tuple(e[a] for a in namen)], index[schl]
                paare += 1
                if np.max(np.abs(gaps[i] - gaps[j])) > tol:
                    verschieden += 1
        out[ax] = {"paare": paare, "verschieden": verschieden, "tot": verschieden == 0}
    return out


def tote_spalten(tabelle, namen, tol: float = 1e-12) -> list[tuple]:
    """Paare von Spalten, die in allen Zeilen gleiche Werte haben (Fall M2: „Or-opt + ILS eingestellt“ gleich Standard in allen Zellen). Handbeispiel H9."""
    t = np.asarray(tabelle, dtype=np.float64)
    paare = []
    for a, b in itertools.combinations(range(t.shape[1]), 2):
        if np.all(np.abs(t[:, a] - t[:, b]) <= tol):
            paare.append((namen[a], namen[b]))
    return paare


def einstellung_text(gegner: str, e: dict) -> str:
    """Kurzbeschreibung einer Einstellung für Tabellen."""
    if gegner == "neustart":
        return f"Start {e['start']}, {'2-opt + Or-opt' if e['nachbarschaft'] == '2opt+oropt' else '2-opt'}, Liste {'aus' if not e['liste'] else e['liste']}"
    if gegner == "ils":
        return f"Kick {e['kick']}, Liste {'aus' if not e['liste'] else e['liste']}, Start {e['start']}"
    return f"T0 {e['t0']} s, Tend {e['tend']} s, Or-opt-Anteil {e['oropt']}, Start {e['start']}"
