"""Behauptungen der README: jede Zahl der Befundtabelle und der Korrekturtabelle wird hier neu gerechnet, zum Teil auf einem zweiten Weg aus den Rohtabellen (nicht über die Funktionen der App).

Die Befundtabelle der README steht zwischen zwei Marken und wird von `tools/ngg_readme_befunde.py` aus `ngg_befunde.befund_zeilen()` geschrieben; der Test vergleicht wortgleich."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

import ngg_befunde as B
import ngg_constants as C
import ngg_costs as K
import ngg_evaluation as E
import ngg_experiments as X
import ngg_stats as ST
import ngg_texts as TX

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")


def _tabelle_der_readme() -> str:
    a, b = README.index(B.MARKE_ANFANG) + len(B.MARKE_ANFANG), README.index(B.MARKE_ENDE)
    return README[a:b].strip("\n")


def test_befundtabelle_der_readme_ist_wortgleich(frozen, netz_tab):
    assert _tabelle_der_readme() == B.tabelle(B.befund_zeilen(frozen, netz_tab))


def test_jeder_testverweis_der_readme_existiert():
    for datei, name in re.findall(r"`(test_[a-z0-9_]+\.py)(?:::(test_[A-Za-z0-9_]+))?`", README):
        text = (ROOT / "tests" / datei).read_text(encoding="utf-8")
        assert name == "" or f"def {name}" in text, (datei, name)


def test_annahmenblock_der_app_gleich_der_readme():
    a = README.index("## Ehrliche Grenzen") + len("## Ehrliche Grenzen")
    b = README.index("## Befunde und Korrekturen")
    assert README[a:b].strip() == TX.ASSUMPTIONS_MARKDOWN


def test_keine_verbotenen_woerter_und_keine_tla():
    assert not re.search(r"\b(TLA|trägt|tragen|Schwanz|Saatwert)\b", README)
    assert not re.search(r"Konfiguration|Parameterwahl|Verfahrenswahl|Wahlregeln|läuft lokal", README)
    assert "—" not in README.split("## Dateistruktur")[0]


def _mean(frozen, fam, v, k):
    return float(np.asarray(frozen["gegner"][fam][v][str(k)], dtype=np.float64).mean())


def test_befund_einstellung(frozen):
    """Zweiter Weg: Mittel direkt aus den Rohtabellen (Seeds x Instanzen), Intervall über gepaarte Differenzen je Instanz."""
    for g, k in (("neustart", 1), ("ils", 8), ("anneal", 8)):
        a = np.asarray(frozen["gegner"]["gleich"][f"{g}_std"][str(k)])
        b = np.asarray(frozen["gegner"]["gleich"][f"{g}_tuned"][str(k)])
        assert f"von {E.de(a.mean())} auf {E.de(b.mean())} %" in README
        d = (a - b).mean(axis=0)
        lo, hi = ST.bootstrap_ci(d)
        assert f"[{E.de_vz(lo)}; {E.de_vz(hi)}]" in README
    a = np.asarray(frozen["gegner"]["gleich"]["neustart_std"]["32"])
    assert np.array_equal(a, np.asarray(frozen["gegner"]["gleich"]["neustart_tuned"]["32"]))      # bei 32 Touren: Standard gewählt, identisch
    assert "bei 32 Touren dasselbe Verfahren" in README


def test_befund_raster(frozen):
    assert [len(frozen["raster"][g]["einstellungen"]) for g in C.GEGNER] == [12, 8, 24]
    assert K.einstellkosten(12, 20, 3, 190) == 136_800 and K.einstellkosten(12, 20, 3, 24_320) == 17_510_400
    assert "136 800" in README and "17 510 400" in README
    gesamt = sum(190 * k for k in C.K_STUFEN)
    assert [round(K.einstellkosten(r, 20, 3, gesamt) / 1e6, 1) for r in (12, 8, 24)] == [25.2, 16.8, 50.3]
    assert "25,2 (2-opt), 16,8 (ILS), 50,3 Millionen (Annealing)" in README


@pytest.mark.slow
def test_befund_tote_achse():
    """1 von 1 280 Zellen (Zufalls-Seeds 0 bis 7, 20 Abstimmungsinstanzen, 8 Budgets) ändert die ILS-Schwelle etwas; die README nennt diese Zahl."""
    import numpy as np_

    import ngg_search as SR

    ILS = {**C.STANDARD["ils"]}
    kps = [190 * k for k in C.K_STUFEN]
    diff = tot = 0
    for i in range(20):
        ctx, D, _ = X.instanz("gleich", C.VAL_OFFSET + i)
        for r in range(8):
            a = SR.run_gegner(ctx, D, "ils", ILS, r, kps)
            b = SR.run_gegner(ctx, D, "ils", {**ILS, "annahme": "schwelle"}, r, kps)
            for c in kps:
                tot += 1
                diff += abs(a[c][0] - b[c][0]) > 1e-9
    assert tot == 1280 and 0 <= diff <= 3 and "1 von 1 280" in README and np_.isfinite(diff)           # gemessen: 1 (Band für Plattformen, die im letzten Bit anders rechnen)


def test_befund_budget(frozen, netz_tab):
    """Zweiter Weg: Klasse je Zelle aus den Rohtabellen (Gegner minus Netz je Instanz, Bootstrap), bester Gegner nach kleinster mittlerer Lücke unter den drei Gegnern der Einstellung."""
    for netz in ("zeiger", "merkmal"):
        z = {"tuned": 0, "standard": 0}
        for fam in C.FAMILIEN:
            for k in C.K_STUFEN:
                zelle = netz_tab["netze"][netz]["zellen"][fam]["modi"]["greedy" if k == 1 else f"sampling_{k}"]
                nt = np.asarray(zelle["gap"]).mean(axis=0)
                for art, suffix in (("tuned", "tuned"), ("standard", "std")):
                    kandidaten = {g: np.asarray(frozen["gegner"][fam][f"{g}_{suffix}"][str(k)]).mean(axis=0) for g in C.GEGNER}
                    best = min(kandidaten, key=lambda g: kandidaten[g].mean())
                    r = ST.vergleich(kandidaten[best], nt)
                    z[art] += r["klasse"] == "netz"
        assert z["tuned"] == 0
        zeile = [s for s in README.split("\n") if s.startswith(f"| E2: {C.NETZ_NAMEN[netz]} gegen die Gegner")][0]
        assert f"eingestellten Gegner in {z['tuned']} von 24 Zellen" in zeile and f"Standard-Gegner in {z['standard']} von 24 in K" in zeile and "in 0 von 24 in O" in zeile


def test_befund_kontrolle(frozen, netz_tab):
    kon = frozen["kontrolle"]["gleich"]
    fi, nn = np.mean([x["fi"]["gap"] for x in kon]), np.mean([x["nn"]["gap"] for x in kon])
    netz = np.asarray(netz_tab["netze"]["merkmal"]["zellen"]["gleich"]["modi"]["greedy"]["gap"]).mean()
    assert f"Farthest Insertion {E.de(fi)} %, der Nächste Nachbar {E.de(nn)} %, das Merkmalsnetz {E.de(netz)} %" in README
    ref = frozen["referenz"]
    assert len(ref) == 300
    assert f"Farthest Insertion {E.de(np.mean([x['fi']['gap'] for x in ref]))} %, Nächster Nachbar {E.de(np.mean([x['nn']['gap'] for x in ref]))} %" in README
    # Band der Planung
    assert 1.8 <= np.mean([x["fi"]["gap"] for x in ref]) <= 3.2 and 14 <= np.mean([x["nn"]["gap"] for x in ref]) <= 21 and 150 <= np.mean([x["zufall"]["gap"][0] for x in ref]) <= 200
    assert 1.0 <= fi <= 4.0                                                                   # Band für die 30 Testinstanzen
    # das Netz schlägt den Nächsten Nachbarn bei 1 Tour: Merkmalsnetz in 3 von 3 Familien, Zeigernetz in 2 von 3
    zahl = {}
    for netz_name in ("zeiger", "merkmal"):
        zahl[netz_name] = 0
        for fam in C.FAMILIEN:
            n_ = np.array([x["nn"]["gap"] for x in frozen["kontrolle"][fam]])
            nt = np.asarray(netz_tab["netze"][netz_name]["zellen"][fam]["modi"]["greedy"]["gap"]).mean(axis=0)
            zahl[netz_name] += ST.vergleich(n_, nt)["klasse"] == "netz"
            f_ = np.array([x["fi"]["gap"] for x in frozen["kontrolle"][fam]])
            assert ST.vergleich(f_, nt)["klasse"] == "gegner"                                 # Farthest Insertion schlägt das Netz in jeder Familie
    assert zahl == {"zeiger": 2, "merkmal": 3}


def test_befund_gesamtkosten(frozen, netz_tab):
    """Zweiter Weg: Budget des Gegners für die Lücke q über np.interp im Logarithmus (Kurve fallend: umgekehrt sortiert), N* = ceil(E / (c_G - c_N))."""
    q = np.asarray(netz_tab["netze"]["merkmal"]["zellen"]["gleich"]["modi"]["greedy"]["gap"]).mean()
    E_train = 182_400_000
    for v, soll in (("neustart_std", 1_179_880), ("nn_mehrfach", 169_429)):
        ks = np.array([190 * k for k in C.K_STUFEN], dtype=float)
        kurve = np.minimum.accumulate([float(np.mean(X.gap_gegner(frozen, "gleich", v, k))) for k in C.K_STUFEN])
        c_g = np.exp(np.interp(q, kurve[::-1], np.log(ks)[::-1]))
        n_stern = int(np.ceil(E_train / (c_g - 190) - 1e-9))
        assert abs(n_stern - soll) <= 2, (v, n_stern)
        assert f"N* rund {E.potenz(soll)}" in README                                          # nur als Größenordnung genannt
    assert "1,0 bis 1,5·10^6" in README and "0,7 bis 2,9·10^5" in README and "1,9 bis 7,5·10^5" in README    # Intervalle der unabhängigen Prüfung
    assert "Farthest Insertion mit k Starts: nie" in README and "2-opt mit Neustarts (eingestellt): nie" in README
    tr = netz_tab["netze"]["zeiger"]["training"]
    assert 960_000 * 3 * tr["operationen_vorwaerts_je_tour"] == pytest.approx(7.1e11, rel=0.01) and "7,1·10^11" in README


def test_befund_ausblick():
    aus = json.loads((ROOT / "ngg_ausblick50.json").read_text(encoding="utf-8"))
    z = {r["name"]: r["gap"] for r in aus["zeilen"]}
    assert (z["Zeigernetz, Greedy (4 000 Schritte, 5 Gewichts-Seeds)"], z["Nächster Nachbar"], z["Farthest Insertion"], z["Nächster Nachbar + 2-opt + Or-opt"]) == (19.72, 22.28, 5.61, 2.19)
    assert "19,72 %" in README and "22,28 %" in README and "5,61 %" in README and "182 von 200" in README
    assert ST.wilson(182, 200) == pytest.approx((86.2, 94.2), abs=0.05)


def test_korrekturtabelle_der_readme(frozen, netz_tab):
    ref = frozen["referenz"]
    m = lambda f: float(np.mean([f(x) for x in ref]))  # noqa: E731
    assert f"| {E.de(m(lambda x: x['fi']['gap']))} % |" in README and f"| {E.de(m(lambda x: x['nn']['gap']))} % |" in README and f"| {E.de(m(lambda x: x['zufall']['gap'][0]), 1)} % |" in README
    mn = np.asarray(netz_tab["netze"]["merkmal"]["zellen"]["gleich"]["modi"]["greedy"]["gap"]).mean()
    zn = np.asarray(netz_tab["netze"]["zeiger"]["zellen"]["gleich"]["modi"]["greedy"]["gap"]).mean()
    assert f"{E.de(mn)} / {E.de(zn)} %" in README
    nn30 = float(np.mean([x["nn"]["gap"] for x in frozen["kontrolle"]["gleich"]]))
    assert E.de(nn30) == "14,58" and E.de(m(lambda x: x["nn"]["gap"])) == "17,46"
    assert f"Farthest Insertion {E.de(float(np.mean([x['fi']['gap'] for x in frozen['kontrolle']['gleich']])))} gegen {E.de(m(lambda x: x['fi']['gap']))} % auf 300" in README
    assert "mit allen 20 Startorten bei 17,01 %, auf den 300 ab Ort 0 bei 17,46 %: 14,58 % ist ein günstiger Startort" in README and "kein Beleg für leichtere Instanzen" in README
    # Annealing und ILS
    assert f"{E.de(_mean(frozen, 'gleich', 'anneal_tuned', 8))} gegen {E.de(_mean(frozen, 'gleich', 'anneal_std', 8))} %" in README
    assert f"{E.de(_mean(frozen, 'gleich', 'ils_tuned', 8))} gegen {E.de(_mean(frozen, 'gleich', 'ils_std', 8))} % bei 8 Touren" in README
    # Gitter, 2 Touren, Standard-Gegner
    r = X.budget_vergleich(frozen, "merkmal", "gitter", 2, "standard", netz_tab)
    mk = r["methoden"][r["best"]]
    assert mk["klasse"] == "gleich" and f"+{E.de(mk['v'])} Punkte, Intervall [{E.de_vz(mk['lo'])}; {E.de_vz(mk['hi'])}]".replace("[−", "[-") in README.replace("−", "-")
    # Zeigernetz gegen eingestellte Gegner: 0 von 24 Zellen
    assert X.zaehle_familien(frozen, "zeiger", 1, "tuned", netz_tab)["z_K"] == 0
    # O der klassischen Verfahren nach Q5
    from ngg_count import konstruktion_K, o_klassisch
    assert o_klassisch(konstruktion_K(20)) == 1520 and "1 520 je Konstruktion" in README
    assert "1,2·10^6" in README and "1,7·10^5" in README
    ks = np.array([190 * k for k in C.K_STUFEN], dtype=float)
    q = mn
    kurve = np.minimum.accumulate([float(np.mean(X.gap_gegner(frozen, "gleich", "neustart_std", k))) for k in C.K_STUFEN])
    c_g = np.exp(np.interp(q, kurve[::-1], np.log(ks)[::-1]))
    assert 1.0e6 <= np.ceil(182_400_000 / (c_g - 190)) <= 1.4e6                              # Band [10^6; 1,4·10^6] für 1,2·10^6
    nn_kurve = np.minimum.accumulate([float(np.mean(X.gap_gegner(frozen, "gleich", "nn_mehrfach", k))) for k in C.K_STUFEN])
    c_n = np.exp(np.interp(q, nn_kurve[::-1], np.log(ks)[::-1]))
    assert 1.5e5 <= np.ceil(182_400_000 / (c_n - 190)) <= 1.9e5                              # Band für 1,7·10^5


def test_standard_ils_und_annealing_liefern_bei_einer_tour_die_naechster_nachbar_tour(frozen):
    """Kernfrage: bei 190 Kandidatenbewertungen verbraucht der Start das Budget; Or-opt + ILS und Annealing in Standardeinstellung haben in jeder Zelle (Familie, Zufalls-Seed, Instanz) die Lücke des Nächsten Nachbarn ab Ort 0.
    2-opt mit Neustarts (Standard) beginnt mit einer Zufallstour und gehört nicht dazu."""
    for fam in C.FAMILIEN:
        nn = np.array([x["nn"]["gap"] for x in frozen["kontrolle"][fam]])
        for v in ("ils_std", "anneal_std"):
            a = np.asarray(frozen["gegner"][fam][v]["1"])
            assert a.shape == (C.GEGNER_SEEDS, len(nn)) and np.allclose(a, nn[None, :], atol=1e-9, rtol=0), (fam, v)
        assert not np.allclose(np.asarray(frozen["gegner"][fam]["neustart_std"]["1"]), nn[None, :], atol=1e-9, rtol=0)
    assert "dieselbe Tour wie der Nächste Nachbar" in README.replace("\n", " ")


def test_netz_mit_doppeltem_budget_liegt_hinter_farthest_insertion(frozen, netz_tab):
    """Farthest Insertion wird mit 190 K gezählt, bewertet real etwa doppelt so viele Kandidaten: das Netz mit 2 Touren (380 K) gegen die Einzeltour ab Ort 0 liegt in 5 von 6 Zellen hinten, in einer (Merkmalsnetz, Gitter) gleichauf."""
    klassen = {}
    for netz in ("merkmal", "zeiger"):
        for fam in C.FAMILIEN:
            fi = np.array([x["fi"]["gap"] for x in frozen["kontrolle"][fam]])
            p = X.netz_punkt(netz, fam, X.netz_modus_fuer(2), 2, netz_tab)
            klassen[(netz, fam)] = ST.vergleich(fi, p["inst"])["klasse"]
    assert sorted(klassen.values()) == ["gegner"] * 5 + ["gleich"] and klassen[("merkmal", "gitter")] == "gleich", klassen
    assert "in 5 von 6 Zellen (2 Netze × 3 Familien) hinter Farthest Insertion und in einer gleichauf (Merkmalsnetz, Gitter)" in README


def test_farthest_insertion_bewertet_real_etwa_doppelt_so_viele_kandidaten():
    """Gezählt nach Regel 190; real: Einfügepositionen (Tourlänge 2 bis n - 1) plus Auswahl des entferntesten Orts (n - 2 bis 1 freie Orte), zusammen rund das Doppelte von n (n - 1) / 2."""
    n = 20
    positionen = sum(range(2, n))
    auswahl = sum(range(1, n - 1))
    assert (positionen, auswahl) == (189, 171) and 1.8 <= (positionen + auswahl) / (n * (n - 1) // 2) <= 2.0


def test_gewichts_seed_streuung_des_merkmalsnetzes(netz_tab):
    """README: Merkmalsnetz bei 1 Tour, Lücke 6,3 bis 7,7 % je Gewichts-Seed (gleichverteilt)."""
    seeds = X.netz_punkt("merkmal", "gleich", "greedy", 1, netz_tab)["seeds"].mean(axis=1)
    assert (E.de(seeds.min(), 1), E.de(seeds.max(), 1)) == ("6,3", "7,7") and "Lücke 6,3 bis 7,7 % je Gewichts-Seed" in README


def test_leichtere_instanzen_nn_alle_startorte_und_farthest_insertion_ab_ort_0(frozen):
    """F15: die 30 Testinstanzen sind beim Nächsten Nachbarn kaum leichter, 14,58 % ist ein günstiger Startort: mit allen 20 Startorten 17,01 % (gegen 17,46 % ab Ort 0 auf den 300)."""
    import ngg_construct as CO

    opt = frozen["wahrheit"]["gleich"]
    alle, ab0 = [], []
    for i in range(30):
        _, D, _ = X.instanz("gleich", i)
        g = [100 * (CO.laenge(D, CO.naechster_nachbar(D, s)[0]) - opt[i]) / opt[i] for s in range(20)]
        alle.append(np.mean(g))
        ab0.append(g[0])
    assert (E.de(np.mean(ab0)), E.de(np.mean(alle))) == ("14,58", "17,01")
    ref = np.array([x["nn"]["gap"] for x in frozen["referenz"]])
    assert E.de(ref.mean()) == "17,46" and abs(ref.std(ddof=1) / 30 ** 0.5 - 1.82) < 0.01                  # Standardfehler für 30 Instanzen: der Unterschied 2,9 ist rund 1,6 Standardfehler
    assert "14,58 % ab Ort 0, aber 17,01 % mit allen 20 Startorten" in README and "wohl etwas leichter" in README


def test_naechster_nachbar_und_farthest_insertion_mehrfachstart_nutzt_hoechstens_20_startorte(frozen):
    """Methodik der README: über 20 Starts hinaus ändert sich die Lücke nicht (32 und 128 Touren gleich), das Budget wird nominal gebucht."""
    for fam in C.FAMILIEN:
        for v in ("nn_mehrfach", "fi_mehrfach"):
            a32, a128 = (np.asarray(X.gap_gegner(frozen, fam, v, k)) for k in (32, 128))
            assert a32.size > 0 and np.array_equal(a32, a128), (fam, v)
    assert "nutzen höchstens die n = 20 Startorte; bei 32 und 128 Touren ändert sich ihre Lücke nicht mehr" in README


def test_gegnerkurve_wird_vor_dem_umkehren_monoton_gemacht():
    s = K.monotonisieren([(190, 5.0), (380, 6.0), (760, 3.0), (1520, 3.5)])
    assert [q for _, q in s] == [5.0, 5.0, 3.0, 3.0]
    assert "vor dem Umkehren zu einer monoton fallenden gemacht (laufendes Minimum" in README


def test_trainingsgroessen_je_netz_stehen_in_der_readme(netz_tab):
    tr = netz_tab["netze"]
    assert (tr["zeiger"]["training"]["schritte"], tr["zeiger"]["training"]["batch"], tr["zeiger"]["training"]["touren"]) == (8000, 120, 960_000)
    assert (tr["merkmal"]["training"]["schritte"], tr["merkmal"]["training"]["batch"], tr["merkmal"]["training"]["touren"]) == (3750, 256, 960_000)
    assert "Zeigernetz 8 000 × 120, Merkmalsnetz 3 750 × 256, jeweils 960 000 Touren" in README


def test_farthest_insertion_real_360_und_gewinnschwelle_rund_eine_million(frozen, netz_tab):
    """F7: das „nie“ gegen Farthest Insertion und den bei 1 Tour eingestellten Gegner gilt in der gezählten Einheit (190); mit dem realen Aufwand 360 ist N* = (E - e) / (360 - 190) rund 1,1·10^6."""
    assert B._fi_real(20) == 360 == sum(range(2, 20)) + sum(range(1, 19)) and (sum(range(2, 20)), sum(range(1, 19))) == (189, 171)
    g = X.gesamtkosten(frozen, "merkmal", "greedy", 1, "fi_mehrfach", True, "gleich", netz_tab)
    assert g["nstar"] is None and g["budget"]["status"] == "schon_am_anfang"
    nreal = B._nstar_real(g)
    assert 1.0e6 <= nreal <= 1.15e6 and E.potenz(nreal) == "1,1·10^6"
    for gv in ("neustart_tuned", "ils_tuned", "anneal_tuned"):                                                # bei 1 Tour wählt die Abstimmung für alle drei Gegner Farthest Insertion als Start
        r = frozen["raster"][gv.split("_")[0]]
        assert r["einstellungen"][r["gewaehlt"][0]]["start"] == "fi"
    for teil in ("mit dem realen Aufwand läge N* bei rund 1,1·10^6", "Farthest Insertion zählt 190 Kandidatenbewertungen je Tour, bewertet real aber 360", "Bei 1 Tour wählt die Abstimmung für alle drei Gegner Farthest Insertion als Startlösung",
                 "Das „nie“ hängt damit an der Zählregel", "der Ort mit dem größten Abstand zur bisherigen Tour"):
        assert teil in README, teil
    text = E.verdict_gesamtkosten("merkmal", g["E"], X.variante_name("fi_mehrfach"), g["q"], 30, g["c_n"], g["c_g"], g["e_g"], g["nstar"], g["o_n"], g["o_g"], g["nstar_o"], status="schon_am_anfang")[1]
    assert "Das gilt in der gezählten Einheit: Farthest Insertion zählt 190" in text and "bewertet real aber etwa 360" in text and "rund einer Million Touren" in text


def test_ein_endlicher_fall_gegen_einen_eingestellten_gegner(frozen, netz_tab):
    """F8: Merkmalsnetz, Gitter, 20 Touren (Mehrfachstart), eingestellter Annealing: N* rund 2,7·10^5; die beiden anderen eingestellten Gegner dort „nie“."""
    g = X.gesamtkosten(frozen, "merkmal", "mehrfach", 20, "anneal_tuned", True, "gitter", netz_tab)
    assert g["nstar"] is not None and abs(g["nstar"] - 272_713) <= 2 and E.potenz(g["nstar"]) == "2,7·10^5" and g["c_n"] == 3800
    assert (round(g["c_g"]), E.de(g["q"], 2), E.de(g["e_g"] / 1e6, 1)) == (4445, "0,73", "6,4")
    for gv in ("neustart_tuned", "ils_tuned"):
        assert X.gesamtkosten(frozen, "merkmal", "mehrfach", 20, gv, True, "gitter", netz_tab)["nstar"] is None
    assert "N* rund 2,7·10^5" in README and "in 1 von 162 Fällen" in README


@pytest.mark.slow
def test_gegen_eingestellte_gegner_ist_nstar_in_genau_einem_von_162_faellen_endlich(frozen, netz_tab):
    """2 Netze × 3 Familien × 9 Einsatzarten (Greedy, Sampling 2, 3, 4, 6, 8, 32, 128, Mehrfachstart 20) × 3 eingestellte Gegner, in K; in O nie."""
    endlich, o_endlich, gesamt = [], 0, 0
    for netz in ("merkmal", "zeiger"):
        for fam in C.FAMILIEN:
            for modus, k in [("greedy", 1)] + [("sampling", k) for k in (2, 3, 4, 6, 8, 32, 128)] + [("mehrfach", 20)]:
                for gv in X.VARIANTEN_TUNED:
                    g = X.gesamtkosten(frozen, netz, modus, k, gv, True, fam, netz_tab)
                    gesamt += 1
                    if g["nstar"] is not None:
                        endlich.append((netz, fam, modus, k, gv))
                    o_endlich += g["nstar_o"] is not None
    assert gesamt == 162 and endlich == [("merkmal", "gitter", "mehrfach", 20, "anneal_tuned")] and o_endlich == 0


@pytest.mark.slow
def test_kicks_je_lauf_der_ils_bei_den_drei_budgets():
    """README, tote Achse: bei 1 520 Kandidatenbewertungen kein Kick, bei 6 080 im Mittel 1,7, bei 24 320 im Mittel 9,2 (6 bis 11); ILS Standard, 20 Abstimmungsinstanzen × 3 Läufe."""
    import ngg_scenario as S
    import ngg_search as SR

    zaehler = {"n": 0}
    orig = SR.kick

    def gezaehlt(*a, **kw):
        zaehler["n"] += 1
        return orig(*a, **kw)

    SR.kick = gezaehlt
    try:
        erg = {}
        for budget in (1520, 6080, 24320):
            res = []
            for i in range(20):
                ctx, D, _ = X.instanz("gleich", C.VAL_OFFSET + i)
                for s in range(3):
                    zaehler["n"] = 0
                    SR.run_gegner(ctx, D, "ils", C.STANDARD["ils"], S.derive(C.ZWECK_ABSTIMMEN, 1, i, s), [budget])
                    res.append(zaehler["n"])
            erg[budget] = (round(float(np.mean(res)), 1), min(res), max(res))
    finally:
        SR.kick = orig
    assert erg == {1520: (0.0, 0, 0), 6080: (1.7, 1, 2), 24320: (9.2, 6, 11)}, erg
    assert "bei 1 520 Kandidatenbewertungen keiner, bei 6 080 im Mittel 1,7, bei 24 320 im Mittel 9,2 mit 6 bis 11 je Lauf" in README


def test_einfach_ist_gesiezt_und_quellenzeile_liu():
    app = (ROOT / "app.py").read_text(encoding="utf-8")                                                   # der Block „In einfachen Worten“ wird aus der Erklärseite erzeugt
    assert "# erklaerseite:einfach:start" in app and "Stell dir" not in app and "Stellen Sie sich eine Werkstatt vor" in app
    assert "Netze fallen unter gleichen Bedingungen hinter klassische Löser, auch bei kleinen gleichverteilten Instanzen" in TX.QUELLEN
    assert "dass Netze unter gleichen Bedingungen hinter klassische Löser fallen, auch bei kleinen gleichverteilten Instanzen" in README
    assert "eher zu billig gezählt" not in README and "in K ist dieser Kontrollgegner damit zu niedrig gezählt" in README
    assert "Neumessung (Bau dieser Demo)" in README


def test_formelbeschriftung_nennt_d_und_n():
    beschriftung = [b for b, f in TX.FORMELN if b.startswith("Grobe Operationen: Zeigernetz")][0]
    assert "$d = 32$" in beschriftung and "$n = 20$" in beschriftung and "246" in beschriftung
