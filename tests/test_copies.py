"""Kopier-Tests: die kopierten Dateien gleichen ihren Quellen nach dem Ersetzen des Präfixes (übersprungen, wenn die Quelle fehlt, z. B. in der CI), und `ngg_constants.py` führt dieselben Namen und Werte
wie die Quelle, soweit die Kopien sie brauchen. Quellen: `zeigernetz-demo` (znz_ -> ngg_), die Vorlage `rng_splitmix64_exact.py` im Website-Repo."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
QUELLE_1 = ROOT.parent / "zeigernetz-demo"
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _norm(p: Path) -> bytes:
    return p.read_bytes().replace(b"\r\n", b"\n")


@pytest.mark.parametrize("name", ["rngblock", "rngvec", "scenario", "exact"])
def test_kopie_aus_stueck_1_gleicht_der_quelle(name):
    quelle = QUELLE_1 / f"znz_{name}.py"
    if not quelle.exists():
        pytest.skip("zeigernetz-demo nicht vorhanden")
    assert _norm(ROOT / f"ngg_{name}.py") == _norm(quelle).replace(b"znz_", b"ngg_")


def test_rng_ist_die_unveraenderte_vorlage():
    if not VORLAGE.exists():
        pytest.skip("Vorlage nicht vorhanden (CI ohne Website-Repo)")
    assert _norm(ROOT / "ngg_rng.py") == _norm(VORLAGE)


def test_modul_frisch_gleicht_der_quelle():
    quelle = QUELLE_1 / "modul_frisch.py"
    if not quelle.exists():
        pytest.skip("zeigernetz-demo nicht vorhanden")
    assert _norm(ROOT / "modul_frisch.py") == _norm(quelle)


def _modul(pfad: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, pfad)
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


def test_konstanten_gleichen_der_quelle():
    if not (QUELLE_1 / "znz_constants.py").exists():
        pytest.skip("zeigernetz-demo nicht vorhanden")
    q = _modul(QUELLE_1 / "znz_constants.py", "znz_constants_quelle")
    import ngg_constants as C

    for name in ("FAMILIEN", "FAMILIE_HAND", "SEITE", "CLUSTER_ZAHL", "CLUSTER_SIGMA", "GITTER_FAKTOR", "GITTER_RAUSCHEN", "ZWECK_INSTANZ", "MARKE_KLAR", "MARKE_GLEICH", "OPS_JE_KANDIDAT", "VAL_OFFSET"):
        assert getattr(C, name) == getattr(q, name), name
    assert C.BOOTSTRAP_ZIEHUNGEN == q.BOOTSTRAP_ZIEHUNGEN


def test_zwecke_liegen_im_reservierten_bereich():
    import ngg_constants as C

    zwecke = [getattr(C, n) for n in dir(C) if n.startswith("ZWECK_") and n != "ZWECK_INSTANZ"]
    assert zwecke and all(250 <= z <= 299 for z in zwecke) and len(set(zwecke)) == len(zwecke)


def test_kein_numpy_random_im_code():
    for p in ROOT.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"(np|numpy)\.random\.\w|default_rng\(|from numpy import random", text), p.name
