"""Import der Netz-Tabellen aus dem Export von Stück 3: Schema, instanz_hash gegen die erzeugten Instanzen, Werte, fehlende Zellen."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

import ngg_constants as C
import ngg_import as IM
import ngg_scenario as S

EXPORT = Path(__file__).resolve().parent.parent.parent / "rechnen-beim-einsatz-demo" / "data" / "rbe_ngg_export.json"


def test_schema_und_zellen(netz_tab):
    assert netz_tab["schema"] == IM.SCHEMA and set(netz_tab["netze"]) == {"zeiger", "merkmal"}
    for netz, d in netz_tab["netze"].items():
        assert set(d["zellen"]) == set(C.FAMILIEN)
        for fam, z in d["zellen"].items():
            assert len(z["optimum"]) == 30 and len(z["instanz_hash"]) == 30
            assert set(z["modi"]) == {"greedy", "sampling_2", "sampling_3", "sampling_4", "sampling_6", "sampling_8", "sampling_32", "sampling_128", "mehrfach", "mehrfach_verbessert"}
            for m in z["modi"].values():
                g = np.asarray(m["gap"])
                assert g.shape == (5, 30) and np.isfinite(g).all() and g.min() > -1e-3        # nie unter dem Optimum (Rundung auf 4 Stellen)


def test_instanz_hash_gleich_den_erzeugten_instanzen(netz_tab):
    for netz in netz_tab["netze"].values():
        for fam, z in netz["zellen"].items():
            for i in (0, 7, 29):
                assert IM.instanz_hash(S.make_instance(fam, C.N, i)[0]) == z["instanz_hash"][i]


def test_optimum_gleich_dem_eigenen_held_karp(netz_tab, frozen):
    for netz in netz_tab["netze"].values():
        for fam, z in netz["zellen"].items():
            assert np.allclose(z["optimum"], frozen["wahrheit"][fam], rtol=1e-6)


def test_kosten_und_training(netz_tab):
    z = IM.zelle("zeiger", "gleich", "greedy", 1, netz_tab)
    assert z["K"] == 190 and z["O"] == pytest.approx(246_384.0)
    assert IM.zelle("merkmal", "gleich", "greedy", 1, netz_tab)["O"] == pytest.approx(47_642.33, abs=0.01)
    for k in (2, 3, 4, 6, 8, 32, 128):
        assert IM.zelle("zeiger", "gleich", "sampling", k, netz_tab)["K"] == 190 * k
    assert IM.zelle("zeiger", "gleich", "mehrfach", 20, netz_tab)["K"] == 3800
    tz, tm = IM.training("zeiger", netz_tab), IM.training("merkmal", netz_tab)
    assert (tz["parameter"], tz["touren"], tz["kandidatenbewertungen"]) == (12_480, 960_000, 182_400_000)
    assert (tm["parameter"], tm["touren"], tm["kandidatenbewertungen"]) == (145, 960_000, 182_400_000)
    assert tz["touren"] * tz["kandidaten_je_tour"] == tz["kandidatenbewertungen"]


def test_fehlende_zelle_ist_nicht_gemessen(netz_tab):
    assert IM.zelle("zeiger", "gleich", "sampling", 5, netz_tab) is None
    assert IM.zelle("kein-netz", "gleich", "greedy", 1, netz_tab) is None
    assert IM.gap_je_instanz("zeiger", "gleich", "sampling", 3, netz_tab).shape == (30,)


def test_modus_namen():
    assert IM.modus_name("greedy") == "greedy" and IM.modus_name("sampling", 1) == "greedy" and IM.modus_name("sampling", 8) == "sampling_8" and IM.modus_name("mehrfach", 20) == "mehrfach"


@pytest.mark.skipif(not EXPORT.exists(), reason="Export von Stück 3 nicht vorhanden")
def test_extraktion_aus_dem_export_gleicht_der_datei_und_bricht_bei_falschem_hash_ab(netz_tab):
    datei = json.loads(EXPORT.read_text(encoding="utf8"))
    neu = IM.extrahiere(datei)
    assert neu["netze"]["zeiger"]["zellen"]["gleich"]["modi"]["greedy"]["gap"] == netz_tab["netze"]["zeiger"]["zellen"]["gleich"]["modi"]["greedy"]["gap"]
    kaputt = copy.deepcopy(datei)
    kaputt["exporte"][0]["zellen"][0]["instanz_hash"][3] = "0" * 64
    with pytest.raises(ValueError, match="instanz_hash"):
        IM.extrahiere(kaputt)
    falsch = copy.deepcopy(datei)
    falsch["exporte"][1]["schema"] = "ngg_export_v2"
    with pytest.raises(ValueError, match="Schema"):
        IM.extrahiere(falsch)
    anders = copy.deepcopy(datei)
    anders["exporte"][0]["zellen"][0]["indizes"] = list(range(1, 31))
    with pytest.raises(ValueError):
        IM.extrahiere(anders)
