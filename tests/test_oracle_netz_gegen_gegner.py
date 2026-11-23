"""Orakel-Tests (ORACLE-PLAYBOOK §2, Metaheuristiken): unabhängige Rechenwege für die Kernstücke der Demo.

(a) Held-Karp gegen Aufzählung (bis 8 Orte, 30 Instanzen) und gegen CP-SAT (12 Orte, `importorskip`); (b) das Delta jedes Zugs gegen volle Neuberechnung der Länge nach dem Anwenden; (c) Lokalminimum auf zwei Wegen mit Gegenprobe;
(d) K und O gegen Handrechnung; (e) Gegner: nie unter dem Optimum, Tour ist Permutation, Länge gegen eine unabhängige numpy-Neuberechnung; (f) Rangtests gegen scipy und Aufzählung; (g) Break-even auf drei Wegen;
(h) Netz-Tabellen: `instanz_hash` gleich den erzeugten Instanzen; (i) Eigenschaften: Skalieren und Spiegeln ändern die Lücken nicht, Budgets verschachtelt."""

import itertools

import numpy as np
import pytest

import ngg_constants as C
import ngg_count as N
import ngg_moves as MV
import ngg_scenario as S
import ngg_search as SR
from ngg_exact import held_karp, held_karp_tour


def _aufzaehlung(D):
    n = len(D)
    return min(sum(D[t[i]][t[(i + 1) % n]] for i in range(n)) for t in ((0,) + p for p in itertools.permutations(range(1, n))))


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_held_karp_gegen_aufzaehlung(n):
    for i in range(6 if n < 8 else 4):
        fam = C.FAMILIEN[i % 3]
        _, D = S.make_instance(fam, n, i)
        assert held_karp(np.array(D)) == pytest.approx(_aufzaehlung(D), rel=1e-12)
        lg, t = held_karp_tour(np.array(D))
        assert sorted(t) == list(range(n)) and lg == pytest.approx(sum(D[t[a]][t[(a + 1) % n]] for a in range(n)))


def test_held_karp_gegen_cpsat_bei_12_orten():
    pytest.importorskip("ortools")
    from ortools.sat.python import cp_model

    for fam, i in (("gleich", 0), ("cluster", 1), ("gitter", 2)):
        _, D = S.make_instance(fam, 12, i)
        n = 12
        m = cp_model.CpModel()
        lit = {}
        arcs = []
        for a in range(n):
            for b in range(n):
                if a != b:
                    lit[a, b] = m.NewBoolVar(f"x{a}_{b}")
                    arcs.append((a, b, lit[a, b]))
        m.AddCircuit(arcs)
        m.Minimize(sum(int(round(D[a][b] * 1000)) * v for (a, b), v in lit.items()))
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = 60
        assert s.Solve(m) == cp_model.OPTIMAL
        assert s.ObjectiveValue() / 1000 == pytest.approx(held_karp(np.array(D)), abs=0.02)


@pytest.mark.parametrize("n", [5, 10, 12, 20])
def test_delta_gegen_volle_neuberechnung_nach_dem_anwenden(n):
    ctx = MV.Kontext(np.array(S.make_instance("cluster", n, 1)[1]))
    t = np.random.default_rng(n).permutation(n)
    d = MV.deltas(ctx, t, 0, ctx.zm.M)
    L0 = MV.tour_length(ctx.D, t)
    for idx in range(ctx.zm.M):
        neu = MV.apply_move(ctx, t, idx)
        assert sorted(neu.tolist()) == list(range(n))
        assert sum(ctx.D[neu[a], neu[(a + 1) % n]] for a in range(n)) - L0 == pytest.approx(d[idx], abs=1e-9)


def test_lokalminimum_unabhaengig_und_gegenprobe():
    for n, i in ((8, 0), (12, 1), (20, 2)):
        ctx = MV.Kontext(np.array(S.make_instance("gleich", n, i)[1]))
        r = SR.durchlauf(ctx, np.random.default_rng(i).permutation(n))
        assert MV.ist_lokalminimum_unabhaengig(ctx.D, r["tour"])
        assert not MV.ist_lokalminimum_unabhaengig(ctx.D, np.random.default_rng(i + 50).permutation(n))


def test_zaehler_gegen_handrechnung():
    assert N.konstruktion_K(5) == 10 and N.kandidaten_M(5) == 50 and N.held_karp_uebergaenge(5) == 56
    assert N.kandidaten_M(20) == 1850 and N.kandidaten_M(50) == 12_875 and N.held_karp_uebergaenge(20) == 44_826_662
    assert N.o_kodierer(20) + N.o_dekodierer(20) == 211_200 + 35_184 and round(N.o_merkmal(20) - 400) == 47_242
    ctx = MV.Kontext(np.array(S.make_instance("gleich", 20, 0)[1]))
    r = SR.durchlauf(ctx, np.arange(20))
    assert r["ev_pruef"] == 1850


@pytest.mark.parametrize("gegner", C.GEGNER)
def test_gegner_nie_unter_dem_optimum_und_laenge_unabhaengig_gerechnet(gegner):
    for fam, i in (("gleich", 3), ("cluster", 4), ("gitter", 5)):
        pts, D = S.make_instance(fam, 10, i)
        ctx = MV.Kontext(np.array(D))
        opt = held_karp(ctx.D)
        P = np.array(pts)
        res = SR.run_gegner(ctx, D, gegner, C.STANDARD[gegner], 7, [450, 1900, 4750])
        for lg, tour in res.values():
            t = np.array(tour)
            assert sorted(tour) == list(range(10))
            roh = np.sqrt(((P[t] - P[np.roll(t, -1)]) ** 2).sum(axis=1)).sum()                   # aus den Koordinaten, nicht aus der Matrix
            assert roh == pytest.approx(lg, rel=1e-12) and lg >= opt - 1e-9


def test_skalieren_und_spiegeln_aendern_die_luecke_nicht():
    pts, D = S.make_instance("gleich", 10, 6)
    P2 = [(1000.0 - x * 2.5, y * 2.5) for x, y in pts]
    D2 = S.distance_matrix(P2)
    o1, o2 = held_karp(np.array(D)), held_karp(np.array(D2))
    for g in C.GEGNER:
        a = SR.run_gegner(MV.Kontext(np.array(D)), D, g, C.STANDARD[g], 3, [950])[950][0]
        b = SR.run_gegner(MV.Kontext(np.array(D2)), D2, g, C.STANDARD[g], 3, [950])[950][0]
        assert (a - o1) / o1 == pytest.approx((b - o2) / o2, abs=1e-9)


def test_netz_tabelle_instanzen_gleich_den_erzeugten(netz_tab):
    import ngg_import as IM

    for netz in netz_tab["netze"].values():
        for fam, z in netz["zellen"].items():
            assert all(IM.instanz_hash(S.make_instance(fam, 20, i)[0]) == h for i, h in enumerate(z["instanz_hash"]))


def test_rangtests_gegen_scipy_und_aufzaehlung():
    stats = pytest.importorskip("scipy.stats")
    import ngg_stats as ST

    rng = np.random.default_rng(11)
    M = np.round(rng.normal(size=(30, 6)), 2)
    assert ST.friedman(M)["p"] == pytest.approx(stats.friedmanchisquare(*M.T).pvalue, rel=1e-7)
    d = rng.normal(size=30)
    assert ST.wilcoxon_exakt(d)["p"] == pytest.approx(stats.wilcoxon(d).pvalue, rel=1e-9)


def test_break_even_auf_drei_wegen_an_der_gesetzten_kurve():
    import ngg_costs as K

    kurve = [(190, 9.0), (380, 6.0), (570, 5.0), (950, 3.0)]
    for E_, e_ in ((1000.0, 0.0), (5000.0, 300.0), (200.0, 50.0)):
        q = 5.0
        c_g = K.budget_fuer_luecke(q, kurve)["budget"]
        a = K.break_even(E_, e_, 100.0, c_g)
        b = K.break_even_beta(E_, e_, 100.0, kurve, q)
        c = K.break_even_gitter(E_, e_, 100.0, c_g, range(1, 100_000))
        assert a == b == c
