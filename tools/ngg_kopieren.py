"""Erzeugt die Kopien aus Stück 1 (zeigernetz-demo, Präfix znz_ -> ngg_) und die Vorlage des Zufallsgenerators.

Aufruf (Wurzelordner der Demo):  python tools/ngg_kopieren.py            # schreibt alle Kopien neu
                                  python tools/ngg_kopieren.py --check    # meldet Abweichungen, schreibt nichts

Kopiert wird nur, was der Auftrag erlaubt: Zufallsquelle (Vorlage und vektorisierter Strom), Instanzerzeuger und das exakte Verfahren (Held und Karp).
Die Gegner (Suche, Zählung, Statistik) sind eigene Umsetzungen (Q7), die Netze kommen als Tabellen. `ngg_constants.py` ist keine Kopie: sie führt dieselben
Namen und Werte, die die Kopien brauchen (Test `test_copies.py`). Zeilenenden: der Kopier-Test vergleicht nach Umwandlung von CRLF in LF."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJEKTE = ROOT.parent
QUELLE_1 = PROJEKTE / "zeigernetz-demo"
VORLAGE_RNG = PROJEKTE / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"

AUS_STUECK_1 = ["rngblock", "rngvec", "scenario", "exact"]


def _lf(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def aufgaben():
    """(Ziel, Bytes) aller Textkopien."""
    out = [(ROOT / "ngg_rng.py", _lf(VORLAGE_RNG.read_bytes())), (ROOT / "modul_frisch.py", _lf((QUELLE_1 / "modul_frisch.py").read_bytes()))]
    for n in AUS_STUECK_1:
        out.append((ROOT / f"ngg_{n}.py", _lf((QUELLE_1 / f"znz_{n}.py").read_bytes()).replace(b"znz_", b"ngg_")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    fehler = 0
    for ziel, inhalt in aufgaben():
        if a.check:
            if not ziel.exists() or _lf(ziel.read_bytes()) != inhalt:
                print("ABWEICHUNG:", ziel.name)
                fehler += 1
        else:
            ziel.write_bytes(inhalt)
    print("fertig" if not fehler else f"{fehler} Abweichungen")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
