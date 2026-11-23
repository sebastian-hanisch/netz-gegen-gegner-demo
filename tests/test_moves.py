"""Zugmenge: M(n) Züge, Delta gegen volle Neuberechnung nach dem Anwenden, Permutation, Lokalminimum auf zwei Wegen, Nachbarliste, Vergleich mit Stück 4 (wenn vorhanden)."""

import sys
from pathlib import Path

import numpy as np
import pytest

import ngg_count as N
import ngg_moves as MV
import ngg_scenario as S

QUELLE_4 = Path(__file__).resolve().parent.parent.parent / "zugwahl-lernen-demo"


def _ctx(n, seed=3, familie="gleich"):
    return MV.Kontext(np.array(S.make_instance(familie, n, seed)[1]))


@pytest.mark.parametrize("n", [5, 6, 10, 12, 20, 50])
def test_zahl_der_zuege_ist_m(n):
    zm = MV.zugmenge(n)
    assert zm.M == N.kandidaten_M(n) and zm.m2 == N.kandidaten_2opt(n)


def test_zu_wenige_orte():
    with pytest.raises(ValueError):
        MV.zugmenge(4)


def test_delta_von_hand_handbeispiel(ctx5, D5):
    """2-opt-Zug (Positionen 0, 2) auf der Nächster-Nachbar-Tour 0-4-1-2-3: Delta 6 + 5 - 5 - 8 = -2, danach Tour 0-1-4-2-3 mit Länge 30."""
    t = np.array([0, 4, 1, 2, 3])
    assert ctx5.zm.beschreibe(0) == ("2opt", 0, 2)
    assert MV.deltas(ctx5, t, 0, 1)[0] == pytest.approx(-2.0)
    neu = MV.apply_move(ctx5, t, 0)
    assert neu.tolist() == [0, 1, 4, 2, 3] and MV.tour_length(ctx5.D, neu) == pytest.approx(30.0)


@pytest.mark.parametrize("n", [5, 10, 12, 20])
def test_delta_gleich_neuberechnung_fuer_jeden_zug(n):
    ctx = _ctx(n) if n != 5 else MV.Kontext(np.array([[float(abs(i - j)) + (1.0 if (i + j) % 3 else 0.5) * (i != j) for j in range(5)] for i in range(5)]))
    ctx.D[:] = (ctx.D + ctx.D.T) / 2
    rng = np.random.default_rng(1)                      # nur Testdaten, nicht die Demo
    for _ in range(5):
        t = rng.permutation(n)
        d = MV.deltas(ctx, t, 0, ctx.zm.M)
        L0 = MV.tour_length(ctx.D, t)
        for idx in range(ctx.zm.M):
            neu = MV.apply_move(ctx, t, idx)
            assert MV.ist_permutation(neu, n)
            assert MV.tour_length(ctx.D, neu) - L0 == pytest.approx(d[idx], abs=1e-9)


def test_teilbereiche_stimmen_mit_dem_ganzen_ueberein():
    ctx = _ctx(20)
    t = np.random.default_rng(2).permutation(20)
    ganz = MV.deltas(ctx, t, 0, ctx.zm.M)
    m2 = ctx.zm.m2
    teile = np.concatenate([MV.deltas(ctx, t, 0, 40), MV.deltas(ctx, t, 40, m2 + 10), MV.deltas(ctx, t, m2 + 10, ctx.zm.M)])
    assert np.allclose(ganz, teile)


def test_vergleich_mit_der_zugmenge_aus_stueck_4():
    if not (QUELLE_4 / "zwl_moves.py").exists():
        pytest.skip("zugwahl-lernen-demo nicht vorhanden")
    sys.path.insert(0, str(QUELLE_4))
    try:
        # Stück 4 importiert zwl_constants unter diesem Namen: der Ordner von Stück 4 steht kurz im Suchpfad
        import zwl_moves as ZM  # noqa: F401
    except Exception:
        pytest.skip("Stück 4 nicht importierbar")
    finally:
        sys.path.pop(0)
    ctx = _ctx(12)
    zk = ZM.Kontext(ctx.D)
    t = np.random.default_rng(5).permutation(12)
    d4 = np.sort(ZM.deltas(ctx.D, t, zk.nb))
    assert np.allclose(np.sort(MV.deltas(ctx, t, 0, ctx.zm.M)), d4)


def test_lokalminimum_gegenprobe():
    import ngg_search as SR

    ctx = _ctx(12)
    r = SR.durchlauf(ctx, np.arange(12))
    assert MV.ist_lokalminimum_unabhaengig(ctx.D, r["tour"])
    assert not MV.ist_lokalminimum_unabhaengig(ctx.D, np.random.default_rng(0).permutation(12))     # eine Zufallstour fällt durch
    assert MV.deltas(ctx, r["tour"], 0, ctx.zm.M).min() >= -ctx.eps


def test_nachbarliste_mit_voller_laenge_ist_keine_beschraenkung():
    ctx = _ctx(12)
    t = np.random.default_rng(3).permutation(12)
    delta, rang = MV.deltas(ctx, t, 0, ctx.zm.M, True)
    assert (rang <= 11).all()                                        # jede Kante verbindet höchstens den (n - 1)-nächsten Nachbarn
    assert (rang <= 3).sum() < (rang <= 8).sum() < len(rang)


def test_rangtabelle_symmetrisch_und_ohne_gleichstaende_bei_reellen_punkten():
    ctx = _ctx(10)
    assert (ctx.Rs == ctx.Rs.T).all()
    assert ctx.Rs[np.triu_indices(10, 1)].min() == 1 and ctx.Rs[np.triu_indices(10, 1)].max() <= 9


def test_skalieren_und_spiegeln_aendern_die_entscheidungen_nicht():
    import ngg_search as SR

    p, D = S.make_instance("gleich", 12, 4)
    a = SR.durchlauf(MV.Kontext(np.array(D)), np.arange(12))
    P2 = [(1000.0 - x * 3.7, y * 3.7 + 11.0) for x, y in p]             # gespiegelt, skaliert, verschoben
    D2 = S.distance_matrix(P2)
    b = SR.durchlauf(MV.Kontext(np.array(D2)), np.arange(12))
    assert a["tour"].tolist() == b["tour"].tolist() and a["ev"] == b["ev"]
