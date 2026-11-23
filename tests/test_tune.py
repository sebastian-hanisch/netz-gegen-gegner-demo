"""Abstimmung der Gegner: Raster, Standard im Raster, Wahlregel (Schwelle 0,10), tote Achsen und Spalten, Reproduzierbarkeit, kleiner Lauf."""

import numpy as np

import ngg_constants as C
import ngg_experiments as X
import ngg_scenario as S
import ngg_tune as T


def test_rastergroessen_und_standard_im_raster():
    assert [len(T.einstellungen(g)) for g in C.GEGNER] == [12, 8, 24]
    for g in C.GEGNER:
        liste = T.einstellungen(g)
        std = liste[T.standard_index(g)]
        assert all(std[k] == C.STANDARD[g][k] for k in std)
        assert len({tuple(sorted(e.items())) for e in liste}) == len(liste)       # keine doppelten Einstellungen


def test_gestrichene_achse_steht_nicht_mehr_im_raster():
    assert "annahme" not in C.RASTER["ils"] and C.GESTRICHEN["ils"]["annahme"] == ("besser", "schwelle")


def test_wahlregel_standard_bleibt_unter_der_schwelle():
    m = [1.00, 0.95, 0.80, 0.91]
    assert T.waehle(m, 0) == 2                        # 0,20 Punkte besser: gewählt
    assert T.waehle([1.00, 0.95, 0.91], 0) == 0       # nur 0,09 besser: der Standard bleibt
    assert T.waehle([1.00, 0.90, 0.90], 0) == 1       # genau 0,10: gewählt, bei Gleichstand der kleinste Index
    assert T.waehle([0.5, 0.9, 1.2], 0) == 0 and T.waehle([1.0, 1.0, 1.0], 2) == 2


def test_tote_achsen_an_gesetzter_tabelle():
    liste = [{"a": x, "b": y} for x in (0, 1) for y in ("u", "v")]
    gaps = np.zeros((4, 2, 3, 2))
    gaps[1] += 1.0                                    # (a=0, b=v) weicht ab: b ist lebendig, a nicht
    gaps[3] += 1.0                                    # (a=1, b=v) weicht ebenfalls ab: a bleibt tot
    r = T.tote_achsen(liste, gaps)
    assert r["a"]["tot"] and not r["b"]["tot"] and r["b"]["verschieden"] == 2 and r["a"]["paare"] == 2


def test_tote_spalten_fall_m2():
    """Handbeispiel H9: eine Tabelle, in der „Or-opt + ILS eingestellt“ in allen Zeilen gleich „Standard“ ist."""
    t = np.array([[1.64, 1.64, 2.0], [0.37, 0.37, 0.5], [0.04, 0.04, 0.1]])
    assert T.tote_spalten(t, ["Standard", "eingestellt", "Annealing"]) == [("Standard", "eingestellt")]
    assert T.tote_spalten(t + np.array([[0, 0.01, 0]] * 3), ["a", "b", "c"]) == []


def test_kleine_abstimmung_ist_reproduzierbar_und_waehlt_nie_schlechter_als_der_standard():
    ctxs, Dls, opt = [], [], []
    from ngg_exact import held_karp

    for i in range(3):
        ctx, D, _ = X.instanz("gleich", C.VAL_OFFSET + i)
        ctxs.append(ctx)
        Dls.append(D)
        opt.append(held_karp(ctx.D))
    kps = [190, 760]
    sf = lambda i, r: S.derive(C.ZWECK_ABSTIMMEN, 0, i, r)  # noqa: E731
    a = T.abstimmen("neustart", ctxs, Dls, opt, kps, 2, sf)
    assert a.shape == (12, 2, 3, 2) and np.array_equal(a, T.abstimmen("neustart", ctxs, Dls, opt, kps, 2, sf))
    assert (a > -1e-9).all()
    mittel = a.mean(axis=(2, 3))
    std = T.standard_index("neustart")
    for j in range(2):
        w = T.waehle(mittel[:, j], std)
        assert mittel[w, j] <= mittel[std, j] + 1e-12


def test_einstellung_text():
    assert "Start fi" in T.einstellung_text("neustart", {"start": "fi", "nachbarschaft": "2opt", "liste": 8})
    assert "Kick lokal" in T.einstellung_text("ils", {"kick": "lokal", "liste": 0, "start": "nn"})
    assert "T0 0.8 s" in T.einstellung_text("anneal", C.STANDARD["anneal"])


def test_tabelle_der_messung_gibt_dieselbe_wahl(frozen):
    """Die gespeicherte Abstimmungstabelle führt mit der Wahlregel auf die gespeicherte Wahl; die Wahl liegt auf den Abstimmungsinstanzen nie über dem Standard."""
    for g in C.GEGNER:
        ra = frozen["raster"][g]
        m = np.array(ra["mittel"])
        for j in range(len(C.K_STUFEN)):
            assert T.waehle(m[:, j], ra["standard"]) == ra["gewaehlt"][j]
            assert m[ra["gewaehlt"][j], j] <= m[ra["standard"], j] + 1e-9
        assert ra["instanzen"] == C.N_TUNE and ra["laeufe"] == C.TUNE_LAEUFE
        assert not any(v["tot"] for v in ra["tote_achsen"].values())                # tote Achsen sind gestrichen
