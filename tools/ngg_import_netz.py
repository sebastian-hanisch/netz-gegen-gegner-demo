"""Liest den Export von Stück 3 (`rechnen-beim-einsatz-demo/data/rbe_ngg_export.json`), prüft Schema und `instanz_hash` gegen `ngg_scenario` und schreibt `ngg_netz.json`.

Aufruf (Wurzelordner der Demo, mit der Test-venv):  python tools/ngg_import_netz.py [Pfad zur Exportdatei]
Bricht ab (Exit 1), wenn ein `instanz_hash` nicht zu den hier erzeugten Instanzen passt."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ngg_import as I  # noqa: E402

STANDARD_QUELLE = ROOT.parent / "rechnen-beim-einsatz-demo" / "data" / "rbe_ngg_export.json"


def main() -> int:
    quelle = Path(sys.argv[1]) if len(sys.argv) > 1 else STANDARD_QUELLE
    with open(quelle, encoding="utf8") as f:
        datei = json.load(f)
    try:
        tab = I.extrahiere(datei)
    except ValueError as e:
        print("ABBRUCH:", e)
        return 1
    with open(I.DATEI, "w", encoding="utf8", newline="\n") as f:
        json.dump(tab, f, ensure_ascii=False, separators=(",", ":"))
    n = sum(len(z["modi"]) for nz in tab["netze"].values() for z in nz["zellen"].values())
    print(f"geschrieben: {I.DATEI.name}, {len(tab['netze'])} Netze, {n} Zellen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
