"""Schreibt die Befundtabelle der README (zwischen den Marken BEFUNDE-ANFANG und BEFUNDE-ENDE) aus `ngg_befunde.befund_zeilen()`.

Aufruf (Wurzelordner der Demo, Test-venv):  python tools/ngg_readme_befunde.py          # schreibt
                                              python tools/ngg_readme_befunde.py --check  # meldet Abweichungen"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ngg_befunde as B  # noqa: E402
import ngg_experiments as X  # noqa: E402
import ngg_import as IM  # noqa: E402


def neu_text(readme: str) -> str:
    a, b = readme.index(B.MARKE_ANFANG) + len(B.MARKE_ANFANG), readme.index(B.MARKE_ENDE)
    tab = B.tabelle(B.befund_zeilen(X.lade_frozen(), IM.lade_netz()))
    return readme[:a] + "\n" + tab + "\n" + readme[b:]


def main() -> int:
    p = ROOT / "README.md"
    alt = p.read_text(encoding="utf8").replace("\r\n", "\n")
    neu = neu_text(alt)
    if "--check" in sys.argv:
        print("README gleich" if alt == neu else "README weicht ab")
        return 0 if alt == neu else 1
    p.write_text(neu, encoding="utf8", newline="\n")
    print("geschrieben")
    return 0


if __name__ == "__main__":
    sys.exit(main())
