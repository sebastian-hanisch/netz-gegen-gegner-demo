"""Gemeinsame Fixtures: die Mini-Instanz (Handbeispiel, fünf Orte), an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b).

Rechteck 6 x 8 mit Mittelpunkt: 0 = (0, 0), 1 = (6, 0), 2 = (6, 8), 3 = (0, 8), 4 = (3, 4); alle Abstände ganzzahlig. Von Hand: Optimum 30, Nächster Nachbar ab Ort 0 gleich 0-4-1-2-3 mit Länge 32
und 10 Kandidatenbewertungen, Farthest Insertion 0-1-4-2-3 mit Länge 30, ein 2-opt-Zug auf der Nächster-Nachbar-Tour mit Delta -2, M(5) = 50 Züge, Held-Karp 56 Übergänge."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PUNKTE5 = [(0, 0), (6, 0), (6, 8), (0, 8), (3, 4)]


def _dist(p):
    return [[((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for b in p] for a in p]


@pytest.fixture(scope="session")
def D5():
    return _dist(PUNKTE5)


@pytest.fixture(scope="session")
def ctx5(D5):
    import ngg_moves as MV

    return MV.Kontext(np.array(D5))


@pytest.fixture(scope="session")
def frozen():
    import ngg_experiments as X

    return X.lade_frozen()


@pytest.fixture(scope="session")
def netz_tab():
    import ngg_import as IM

    return IM.lade_netz()
