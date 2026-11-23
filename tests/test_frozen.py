"""Eingefrorene Messung `ngg_frozen.json`: Schema, Größen, Werte, Wahrheit; Neu-Rechnen eines Ausschnitts als Band (nie bytegleich: Linux rechnet im letzten Bit anders); Live gleich Tabelle."""

import numpy as np
import pytest

import ngg_constants as C
import ngg_experiments as X


def test_schema_und_groessen(frozen):
    k = frozen["kopf"]
    assert k["schema"] == "ngg-frozen-1" and k["n"] == 20 and k["testinstanzen"] == 30 and k["abstimmungsinstanzen"] == 20 and k["abstimmung_laeufe"] == 3 and k["gegner_seeds"] == 10
    assert k["budgets_K"] == [190 * x for x in C.K_STUFEN] and k["referenz_instanzen"] == 300
    assert set(frozen["wahrheit"]) == set(C.FAMILIEN) and all(len(v) == 30 for v in frozen["wahrheit"].values()) and len(frozen["wahrheit_abstimmung"]) == 20


def test_alle_werte_endlich_und_nie_unter_der_wahrheit(frozen):
    for fam in C.FAMILIEN:
        for v, je_k in frozen["gegner"][fam].items():
            assert set(je_k) == {str(k) for k in C.K_STUFEN}
            for k, a in je_k.items():
                a = np.asarray(a)
                assert a.shape == (10, 30) and np.isfinite(a).all() and a.min() > -1e-3, (fam, v, k)       # Lücke nie unter 0 (Wahrheit <= jede Länge), 4 Stellen gerundet
        assert len(frozen["kontrolle"][fam]) == 30
        for x in frozen["kontrolle"][fam]:
            for art in C.KONTROLLEN:
                assert all(len(x[art][str(k)]) == 10 for k in C.K_STUFEN)
            assert x["fi"]["gap"] >= -1e-3 and x["nn"]["gap"] >= -1e-3 and x["fi_n"]["gap"] <= x["fi"]["gap"] + 1e-9 and x["nn_n"]["gap"] <= x["nn"]["gap"] + 1e-9
    assert len(frozen["referenz"]) == 300


def test_wahrheit_ist_held_karp_und_stimmt_mit_dem_ausschnitt_von_stueck_3_ueberein(frozen):
    from ngg_exact import held_karp

    for fam in C.FAMILIEN:
        for i in (0, 11, 29):
            ctx, _, _ = X.instanz(fam, i)
            assert held_karp(ctx.D) == pytest.approx(frozen["wahrheit"][fam][i], rel=1e-6)


def test_standard_kurven_der_neustart_und_ils_sind_monoton(frozen):
    for fam in C.FAMILIEN:
        for v in ("neustart_std", "ils_std"):
            m = [float(X.gap_gegner(frozen, fam, v, k).mean()) for k in C.K_STUFEN]
            assert all(a >= b - 1e-9 for a, b in zip(m, m[1:])), (fam, v)


def test_kontrollgegner_konstant_ab_20_starts_und_referenzband(frozen):
    """Mit mehr als 20 Starten ändert sich nichts mehr (alle Orte sind Startorte); die Referenzzeile liegt im Band der Planung (Farthest Insertion 1,5 bis 3,6 %, Nächster Nachbar 14 bis 21 %)."""
    for fam in C.FAMILIEN:
        assert np.array_equal(X.gap_gegner(frozen, fam, "nn_mehrfach", 32), X.gap_gegner(frozen, fam, "nn_mehrfach", 128))
    ref = np.mean([x["fi"]["gap"] for x in frozen["referenz"]])
    assert 1.5 <= ref <= 3.6 and 14 <= np.mean([x["nn"]["gap"] for x in frozen["referenz"]]) <= 21


@pytest.mark.slow
def test_neu_rechnen_eines_ausschnitts_als_band(frozen):
    """3 Instanzen je Familie x 3 Zufalls-Seeds x {2-opt-Neustart, Annealing} bei k = 8 und 32: das Mittel liegt höchstens 0,5 Prozentpunkte neben der Datei."""
    for fi, fam in enumerate(C.FAMILIEN):
        for g in ("neustart", "anneal"):
            alt, neu = [], []
            for i in range(3):
                ctx, Dl, _ = X.instanz(fam, i)
                opt = frozen["wahrheit"][fam][i]
                for s in range(3):
                    res = X.lauf_gegner(ctx, Dl, fi, i, s, g, frozen["raster"][g], [8, 32], False)
                    for k in (8, 32):
                        neu.append(100.0 * (res[k][0] - opt) / opt)
                        alt.append(frozen["gegner"][fam][f"{g}_std"][str(k)][s][i])
            assert abs(np.mean(neu) - np.mean(alt)) <= 0.5


@pytest.mark.slow
@pytest.mark.parametrize("g", C.GEGNER)
def test_live_gleich_tabelle(frozen, g):
    """Gleicher Code und gleiche Zufalls-Seeds: die Live-Rechnung trifft die Tabelle (Band 0,01 für die Rundung auf 4 Stellen)."""
    for tuned in (False, True):
        live = X.live_gegner("gleich", 3, 2, g, 4, tuned, frozen)
        tab = X.gap_gegner(frozen, "gleich", f"{g}_{'tuned' if tuned else 'std'}", 4)[:2, :3]
        assert np.allclose(live, tab, atol=1e-3)


def test_live_verlauf_ist_wie_die_tabelle(frozen):
    lv = X.live_verlauf("gitter", 2, 2, frozen, ("neustart_tuned", "anneal_std"))
    for v in lv:
        for k in C.K_STUFEN:
            assert np.allclose(lv[v][k]["gap"], X.gap_gegner(frozen, "gitter", v, k)[:2, 2], atol=1e-3)
            assert len(lv[v][k]["tour"]) == 20


def test_kontrolle_live_gleich_tabelle(frozen):
    kl = X.live_kontrolle("cluster", 3, frozen)
    for i, x in enumerate(kl):
        t = frozen["kontrolle"]["cluster"][i]
        assert x["nn"] == t["nn"] and x["fi_n"] == t["fi_n"] and x["zufall"]["gap"][0] == t["zufall"]["gap"][0]
