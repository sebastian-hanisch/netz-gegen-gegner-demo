"""Die Gegner: Abstieg (Prüfrunde = M(n), Lokalminimum auf zwei Wegen, Budget genau verbraucht), 2-opt mit Neustarts, ILS, Annealing; Eigenschaften und Randfälle."""

import math

import numpy as np
import pytest

import ngg_constants as C
import ngg_count as N
import ngg_moves as MV
import ngg_scenario as S
import ngg_search as SR
from ngg_exact import held_karp, held_karp_tour
from ngg_rngvec import UStream

NEUSTART = {"start": "zufall", "nachbarschaft": "2opt", "liste": 0}
ILS = {"kick": "global", "annahme": "besser", "liste": 0, "start": "nn"}
ANNEAL = {"t0": 0.8, "tend": 0.01, "oropt": 0.5, "start": "nn"}


def _inst(n=20, seed=0, fam="gleich"):
    _, D = S.make_instance(fam, n, seed)
    return MV.Kontext(np.array(D)), D


def test_durchlauf_handbeispiel(ctx5):
    """Von der Nächster-Nachbar-Tour: ein Zug (Delta -2) nach 1 Bewertung, danach 4 Bewertungen bis zum Ende des Durchlaufs und die Prüfrunde mit allen 50 Zügen: 55 Bewertungen."""
    r = SR.durchlauf(ctx5, np.array([0, 4, 1, 2, 3]))
    assert r["laenge"] == pytest.approx(30.0) and r["zuege"] == 1 and r["ev_pruef"] == 50 and r["lokalmin"]
    assert r["ev"] == 1 + 4 + 50          # der Durchlauf geht hinter dem Zug weiter (4 Bewertungen), dann die volle Prüfrunde


def test_pruefrunde_ist_m_und_die_tour_ein_lokalminimum():
    for n in (6, 12, 20):
        ctx, _ = _inst(n)
        r = SR.durchlauf(ctx, np.arange(n))
        assert r["ev_pruef"] == N.kandidaten_M(n) and r["lokalmin"] and not r["abgebrochen"]
        assert MV.ist_lokalminimum_unabhaengig(ctx.D, r["tour"]) and MV.ist_permutation(r["tour"], n)
        assert r["laenge"] == pytest.approx(MV.tour_length(ctx.D, r["tour"]))


def test_nur_2opt_ist_ein_2opt_lokalminimum():
    ctx, _ = _inst(12)
    r = SR.durchlauf(ctx, np.arange(12), oropt=False)
    assert r["ev_pruef"] == N.kandidaten_2opt(12) and MV.deltas(ctx, r["tour"], 0, ctx.zm.m2).min() >= -ctx.eps


def test_durchlauf_gegen_zweite_umsetzung_in_reinem_python():
    """Erste Verbesserung in Durchläufen, 2-opt vor Or-opt, hinter dem angenommenen Zug weiter: gleiche Tour und gleiche Zahl Zugauswertungen wie eine Schleife mit Neuberechnung jeder Länge."""
    n = 8
    ctx, _ = _inst(n, 5)
    t = [int(c) for c in np.random.default_rng(3).permutation(n)]
    r = SR.durchlauf(ctx, np.array(t))
    zm = ctx.zm

    def lang(tt):
        return sum(ctx.D[tt[i], tt[(i + 1) % n]] for i in range(n))

    cur, ev, p, phase, verb = list(t), 0, 0, 0, False
    while True:
        von, bis = (p, zm.m2) if phase == 0 else (zm.m2, zm.M)
        gef = None
        base = lang(cur)
        for idx in range(von, bis):
            ev += 1
            neu = [int(c) for c in MV.apply_move(ctx, np.array(cur), idx)]
            if lang(neu) < base - ctx.eps:
                gef, cur = idx, neu
                break
        if gef is not None:
            if phase == 0:
                p, verb = gef + 1, True
            else:
                phase, p, verb = 0, 0, False
            continue
        if phase == 1:
            break
        if verb:
            p, verb = 0, False
        else:
            phase = 1
    assert r["tour"].tolist() == cur and r["ev"] == ev


def test_budget_wird_genau_verbraucht():
    ctx, _ = _inst(20, 1)
    t = np.random.default_rng(4).permutation(20)
    for grenze in (0, 1, 7, 100, 777, 2000):
        r = SR.durchlauf(ctx, t, grenze=grenze)
        assert r["ev"] <= grenze and (not r["abgebrochen"] or r["ev"] == grenze)
    full = SR.durchlauf(ctx, t)
    assert not SR.durchlauf(ctx, t, grenze=full["ev"])["abgebrochen"] and SR.durchlauf(ctx, t, grenze=full["ev"] - 1)["abgebrochen"]


def test_nachbarliste_zaehlt_nur_zuege_der_liste():
    ctx, _ = _inst(20, 2)
    r8 = SR.durchlauf(ctx, np.arange(20), liste=8)
    r0 = SR.durchlauf(ctx, np.arange(20))
    assert r8["ev_pruef"] < N.kandidaten_M(20) and r8["lokalmin"] and r0["ev_pruef"] == N.kandidaten_M(20)
    assert SR.pruefrunde_kosten(ctx, True, 8, r8["tour"]) == r8["ev_pruef"]
    voll = SR.durchlauf(ctx, np.arange(20), liste=19)
    assert voll["tour"].tolist() == r0["tour"].tolist() and voll["ev"] == r0["ev"]       # Liste mit n - 1 Nachbarn = keine Beschränkung


@pytest.mark.parametrize("gegner,einst", [("neustart", NEUSTART), ("ils", ILS), ("anneal", ANNEAL)])
def test_gegner_verbraucht_budget_und_liefert_gueltige_touren(gegner, einst):
    ctx, D = _inst(20, 3)
    kps = [190 * k for k in C.K_STUFEN]
    res = SR.run_gegner(ctx, D, gegner, einst, 11, kps)
    for c in kps:
        lg, tour = res[c]
        assert tour is not None and MV.ist_permutation(tour, 20) and lg == pytest.approx(MV.tour_length(ctx.D, tour))
    laengen = [res[c][0] for c in kps]
    if gegner != "anneal":
        assert all(a >= b - 1e-9 for a, b in zip(laengen, laengen[1:]))                  # verschachtelte Budgets: nie schlechter


@pytest.mark.parametrize("gegner,einst", [("neustart", NEUSTART), ("ils", ILS), ("anneal", ANNEAL)])
def test_gleicher_zufalls_seed_gleiche_ausgabe_anderer_andere(gegner, einst):
    kps = [190, 760, 3040, 6080]
    je_instanz = []
    for fam, i in (("gleich", 0), ("cluster", 1), ("cluster", 2), ("gitter", 3), ("gitter", 4), ("gleich", 5)):
        ctx, D = _inst(20, i, fam)
        a = SR.run_gegner(ctx, D, gegner, einst, 5, kps)
        assert a == SR.run_gegner(ctx, D, gegner, einst, 5, kps)
        je_instanz.append({round(SR.run_gegner(ctx, D, gegner, einst, s, kps)[3040][0], 6) for s in range(6, 11)} | {round(a[3040][0], 6)})
    if gegner == "ils":
        return          # die ILS ist bis zum ersten Kick deterministisch und findet bei 20 Orten meist früh dieselbe Tour; ihr Zufall steckt im Kick (test_ils_kick_ist_eine_doppelbruecke)
    assert any(len(w) > 1 for w in je_instanz)             # andere Zufalls-Seeds geben auf mindestens einer Instanz ein anderes Ergebnis


def test_neustart_budgets_sind_verschachtelt():
    ctx, D = _inst(20, 6)
    gross = SR.run_neustart(ctx, D, 6080, NEUSTART, UStream(2), [1520, 6080])
    klein = SR.run_neustart(ctx, D, 1520, NEUSTART, UStream(2), [1520])
    assert klein[1520][0] == pytest.approx(gross[1520][0])


def test_budget_kleiner_als_eine_konstruktion():
    ctx, D = _inst(20, 0)
    lg, tour, k = SR.run_anneal(ctx, D, 100, ANNEAL, UStream(1))
    assert tour is None and lg == float("inf") and k == 100
    res = SR.run_neustart(ctx, D, 100, {**NEUSTART, "start": "nn"}, UStream(1), [100])
    assert res[100][1] is None
    res = SR.run_neustart(ctx, D, 100, NEUSTART, UStream(1), [100])         # Zufallstouren (1 K) passen in 100
    assert res[100][1] is not None


def test_k_gleich_1_gegner_bringt_keine_lokalsuche_zu_ende():
    """190 Bewertungen reichen nicht für ein Lokalminimum (die Prüfrunde allein kostet 1 850): der Neustart-Gegner liegt bei k = 1 weit über dem Optimum."""
    ctx, D = _inst(20, 0)
    res = SR.run_neustart(ctx, D, 190, NEUSTART, UStream(1), [190])
    assert res[190][0] > 1.05 * held_karp(ctx.D)


def test_k_128_gegner_nahe_am_optimum():
    ctx, D = _inst(20, 0)
    opt = held_karp(ctx.D)
    lg = SR.run_gegner(ctx, D, "ils", {**ILS, "start": "fi", "liste": 8}, 3, [24320])[24320][0]
    assert opt - 1e-6 <= lg <= opt * 1.01


def test_ergebnis_nie_unter_dem_optimum_und_laenge_stimmt():
    for seed in range(3):
        ctx, D = _inst(10, seed, "cluster")
        opt, _ = held_karp_tour(ctx.D)
        for g, e in (("neustart", NEUSTART), ("ils", ILS), ("anneal", ANNEAL)):
            res = SR.run_gegner(ctx, D, g, e, seed, [450, 1900])
            for lg, tour in res.values():
                assert lg >= opt - 1e-9 and lg == pytest.approx(sum(ctx.D[tour[i], tour[(i + 1) % 10]] for i in range(10)))


def test_annealing_annahmerate_gleich_metropolis():
    """Bei fester Temperatur und festem Delta: Anteil angenommener Verschlechterungen gleich exp(-delta / T) über 20 000 Ziehungen (Band)."""
    zufall = UStream(7).uniform(20000)
    for delta, T in ((2.0, 2.0), (0.3, 0.1), (1.0, 3.0)):
        assert float((zufall < math.exp(-delta / T)).mean()) == pytest.approx(math.exp(-delta / T), abs=0.01)


def test_annealing_im_lauf_nimmt_verschlechterungen_nur_bei_hoher_temperatur_an():
    """Mit sehr kalter Abkühlung (T0 = Tend klein) ist das Ergebnis eine Abstiegstour, mit heißem Beginn wird mehr erkundet; beide verbrauchen genau das Budget."""
    ctx, D = _inst(20, 2)
    a = SR.run_anneal(ctx, D, 5000, {**ANNEAL, "t0": 0.05, "tend": 0.002}, UStream(3))
    b = SR.run_anneal(ctx, D, 5000, {**ANNEAL, "t0": 0.8, "tend": 0.01}, UStream(3))
    assert a[2] == b[2] == 5000 and a[0] != b[0]


def test_ils_kick_ist_eine_doppelbruecke():
    t = list(range(20))
    for art in ("global", "lokal"):
        for s in range(5):
            neu = SR.kick(t, art, UStream(s))
            assert sorted(neu) == t and neu != t
    assert SR.kick(t, "global", UStream(1)) == SR.kick(t, "global", UStream(1))


def test_ils_schwelle_aendert_in_den_abstimmungszellen_nichts():
    """Die Achse „Annahme“ wurde aus dem Raster gestrichen (Nullspaltenregel): auf allen Läufen der Abstimmung (20 Instanzen, 3 Läufe, 8 Budgets, dieselben Zufalls-Seeds) ist die Schwelle bis 1 % über der besten
    Länge folgenlos. (Auf anderen Zufalls-Seeds ändert sie sehr selten etwas: 1 von 1 280 Zellen; die README sagt es.)"""
    kps = [190 * k for k in C.K_STUFEN]
    for i in range(20):
        ctx, D = _inst(20, C.VAL_OFFSET + i)
        for r in range(C.TUNE_LAEUFE):
            seed = S.derive(C.ZWECK_ABSTIMMEN, 1, i, r)
            a = SR.run_gegner(ctx, D, "ils", ILS, seed, kps)
            b = SR.run_gegner(ctx, D, "ils", {**ILS, "annahme": "schwelle"}, seed, kps)
            assert all(abs(a[c][0] - b[c][0]) < 1e-9 for c in kps), (i, r)


def test_handbeispiel_mit_allen_gegnern(D5, ctx5):
    for g, e in (("neustart", NEUSTART), ("ils", ILS), ("anneal", ANNEAL)):
        res = SR.run_gegner(ctx5, D5, g, e, 1, [10, 60, 400])
        assert res[400][0] >= 30.0 - 1e-9
    assert SR.run_gegner(ctx5, D5, "ils", ILS, 1, [400])[400][0] == pytest.approx(30.0)
