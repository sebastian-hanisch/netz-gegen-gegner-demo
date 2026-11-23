"""Befundtabelle der README: jede Zeile wird aus den eingefrorenen Tabellen und den Verdikt-Funktionen der App gerechnet (dieselben Zahlen wie in der App); `tests/test_claims.py` vergleicht die README wortgleich.

Zeilen: (Frage, Ergebnis, Test). Die Ergebnisse gelten für die Voraussetzungen im Text (20 Orte, 30 Testinstanzen je Familie, Gegner auf 20 anderen Instanzen abgestimmt, eigene Umsetzung)."""

import json
from pathlib import Path

import numpy as np

import ngg_constants as C
import ngg_costs as K
import ngg_evaluation as E
import ngg_experiments as X
import ngg_stats as ST
from ngg_count import held_karp_uebergaenge, kandidaten_M, konstruktion_K

MARKE_ANFANG = "<!-- BEFUNDE-ANFANG -->"
MARKE_ENDE = "<!-- BEFUNDE-ENDE -->"


def _fi_real(n: int) -> int:
    """Reale Bewertungen einer Farthest-Insertion-Tour: Einfügepositionen (Tourlänge 2 bis n - 1) plus Auswahlvergleiche (n - 2 bis 1 freie Orte); gezählt werden n (n - 1) / 2."""
    return sum(range(2, n)) + sum(range(1, n - 1))


def _nstar_real(g: dict) -> float:
    """N* für 1 Tour, wenn der Gegner (Farthest Insertion, e_G = 0 gegen den eingestellten: dessen Einstellkosten) mit dem realen Aufwand statt mit der Zählung 190 gerechnet wird."""
    return (g["E"] - g["e_g"]) / (_fi_real(20) - g["c_n"])


def _einstellung(fr, g, k):
    w = X.einstellung_wirkung(fr, g, "gleich", k)
    return E.verdict_einstellung(g, w["m_t"], w["r"], w["e_f"], k, w["m"], w["a"], w["b"], w["lo"], w["hi"], w["identisch"])[1]


def zellen_zaehlung(fr, tab, netz: str, einstellung: str, einheit: str) -> tuple[int, int, list]:
    """In wie vielen der 24 Zellen (3 Familien × 8 Budgets) schlägt das Netz den besten Gegner? Rückgabe (Zahl, Zellen, Liste der Budgets mit Treffer)."""
    z, n, ks = 0, 0, []
    for k in C.K_STUFEN:
        zf = X.zaehle_familien(fr, netz, k, einstellung, tab)
        a = zf["z_K"] if einheit == "K" else zf["z_O"]
        z += a
        n += zf["gemessen"]
        if a:
            ks.append(k)
    return z, n, ks


def befund_zeilen(fr: dict, tab: dict, ausblick: dict | None = None) -> list[tuple[str, str, str]]:
    zeilen = []
    start_fi = all(fr["raster"][g]["einstellungen"][fr["raster"][g]["gewaehlt"][0]]["start"] == "fi" for g in C.GEGNER)
    zeilen.append(("E1: Sind die Gegner eingestellt? 2-opt mit Neustarts, 1 Tour", _einstellung(fr, "neustart", 1)
                   + (" Bei 1 Tour wählt die Abstimmung für alle drei Gegner Farthest Insertion als Startlösung: der eingestellte Gegner ist dort eine Farthest-Insertion-Tour, und der Gewinn der Einstellung ist der Wechsel der Startlösung, keine feine Einstellung." if start_fi else ""),
                   "`test_claims.py::test_befund_einstellung`"))
    zeilen.append(("E1: Or-opt + ILS, 8 Touren", _einstellung(fr, "ils", 8) + " Auf 60 frischen gleichverteilten Instanzen (unabhängige Prüfung, nicht in der Suite) fiel die Wirkung bei 8 Touren kleiner aus: +0,33 Punkte mit Null im Intervall; "
                                                  "die Richtung ist belegt, die Größe nicht.", "`test_claims.py::test_befund_einstellung`"))
    zeilen.append(("E1: Simulated Annealing, 8 Touren", _einstellung(fr, "anneal", 8), "`test_claims.py::test_befund_einstellung`"))
    zeilen.append(("E1: 2-opt mit Neustarts, 32 Touren", _einstellung(fr, "neustart", 32), "`test_claims.py::test_befund_einstellung`"))
    zeilen.append(("E1: Raster und Einstellkosten", (f"Raster {len(fr['raster']['neustart']['einstellungen'])} / {len(fr['raster']['ils']['einstellungen'])} / {len(fr['raster']['anneal']['einstellungen'])} Einstellungen "
                                                   f"(2-opt / ILS / Annealing), je Budget auf {C.N_TUNE} Instanzen mit {C.TUNE_LAEUFE} Läufen gewählt; Einstellkosten des 2-opt-Gegners bei 1 Tour {E.zahl(K.einstellkosten(12, 20, 3, 190))} "
                                                   f"Kandidatenbewertungen, bei 128 Touren {E.zahl(K.einstellkosten(12, 20, 3, 24320))}"), "`test_claims.py::test_befund_raster`"))
    zeilen.append(("E1: Tote Rasterachse", "Die Achse „Annahme“ der ILS (Schwelle bis 1 % über der besten Länge gegen „nicht schlechter“) änderte in der Standard-Einstellung der ILS in 0 von 480 Zellen der Abstimmung und in 1 von 1 280 Zellen auf anderen Zufalls-Seeds etwas und wurde gestrichen. "
                   "Über alle 8 Einstellungen des ILS-Rasters änderte sie bei Budgets bis 24 320 Kandidatenbewertungen in 0 von 3 840 Zellen (8 Einstellungen × 20 Instanzen × 3 Läufe × 8 Budgets) etwas (unabhängige Prüfung, nicht in der Suite); "
                   "bei 20 Orten kostet jeder Abstieg mindestens eine Prüfrunde, darum bleiben je Lauf im Mittel höchstens rund 9 Kicks (bei 1 520 Kandidatenbewertungen keiner, bei 6 080 im Mittel 1,7, bei 24 320 im Mittel 9,2 mit 6 bis 11 je Lauf; Nachzählung der unabhängigen Prüfung, nicht in der Suite), "
                   "die Achse hat in diesem Bereich wenig Gelegenheit zu wirken; über 24 320 Kandidatenbewertungen hinaus ist sie nicht geprüft.",
                   "`test_search.py::test_ils_schwelle_aendert_in_den_abstimmungszellen_nichts`, `test_claims.py::test_befund_tote_achse`"))
    for netz in ("zeiger", "merkmal"):
        zt, n, kt = zellen_zaehlung(fr, tab, netz, "tuned", "K")
        zs, _, ks = zellen_zaehlung(fr, tab, netz, "standard", "K")
        zo, _, _ = zellen_zaehlung(fr, tab, netz, "tuned", "O")
        zso, _, _ = zellen_zaehlung(fr, tab, netz, "standard", "O")
        zeilen.append((f"E2: {C.NETZ_NAMEN[netz]} gegen die Gegner, K und O", (
            f"Das {C.NETZ_NAMEN[netz]} schlägt den besten eingestellten Gegner in {zt} von {n} Zellen (3 Familien × 8 Budgets) in K und in {zo} von {n} in O; den besten Standard-Gegner in {zs} von {n} in K"
            f"{(' (nur bei ' + E.touren(ks[0]) + ')') if zs and len(ks) == 1 else ''} und in {zso} von {n} in O."), "`test_claims.py::test_befund_budget`"))
    kp = {(n, f, e): X.kipppunkt(fr, n, f, e, tab) for n in ("zeiger", "merkmal") for f in C.FAMILIEN for e in ("tuned", "standard")}

    def _kp_text(e):
        werte = [v for (n, f, ee), v in kp.items() if ee == e]
        teile = [f"bei k = {k} in {sum(1 for v in werte if v == k)} von {len(werte)} Zellen" for k in sorted({v for v in werte if v is not None})]
        if any(v is None for v in werte):
            teile.append(f"in {sum(1 for v in werte if v is None)} von {len(werte)} Zellen bis k = 8 nicht")
        return ", ".join(teile)

    zeilen.append(("E2: Kipppunkt (erstes k aus 2, 3, 4, 6, 8, bei dem ein Gegner das Netz schlägt; 2 Netze × 3 Familien)", (
        "gegen die eingestellten Gegner " + _kp_text("tuned") + "; gegen die Standard-Gegner " + _kp_text("standard")), "`test_claims.py::test_befund_budget`"))
    # E3: eine Konstruktion, Merkmalsnetz, gleichverteilt, 30 Instanzen × 10 Zufalls-Seeds (eingefroren)
    fam = "gleich"
    kon = fr["kontrolle"][fam]
    nn = np.array([x["nn"]["gap"] for x in kon])
    fi = np.array([x["fi"]["gap"] for x in kon])
    nz = X.netz_punkt("merkmal", fam, "greedy", 1, tab)
    z0 = float(np.mean([np.mean(x["zufall"]["gap"]) for x in kon]))
    z1 = float(np.mean([np.mean(x["zufall"]["nach"]) for x in kon]))
    zeilen.append(("E3: Eine Konstruktion, Merkmalsnetz, gleichverteilt", E.verdict_kontrolle(konstruktion_K(C.N), float(fi.mean()), float(nn.mean()), nz["mittel"], "merkmal", C.N_TEST, C.NETZ_SEEDS,
                                                                                           ST.vergleich(nn, nz["inst"])["klasse"], ST.vergleich(fi, nz["inst"])["klasse"], z0, z1)[1], "`test_claims.py::test_befund_kontrolle`"))
    ref = fr["referenz"]
    m = lambda f: float(np.mean([f(x) for x in ref]))  # noqa: E731
    zeilen.append(("E3: Referenzzeile, 300 gleichverteilte Instanzen", (
        f"Farthest Insertion {E.de(m(lambda x: x['fi']['gap']))} %, Nächster Nachbar {E.de(m(lambda x: x['nn']['gap']))} %, Zufallstour {E.de(m(lambda x: x['zufall']['gap'][0]), 1)} %; nach Verbesserung bis zum Lokalminimum "
        f"{E.de(m(lambda x: x['fi']['nach']), 3)} % (Farthest Insertion, {E.zahl(m(lambda x: x['fi']['ev']))} Zugauswertungen), {E.de(m(lambda x: x['nn']['nach']), 3)} % (Nächster Nachbar, {E.zahl(m(lambda x: x['nn']['ev']))}), "
        f"{E.de(m(lambda x: x['zufall']['nach'][0]), 3)} % (Zufallstour, {E.zahl(m(lambda x: x['zufall']['ev'][0]))})"), "`test_claims.py::test_befund_kontrolle`"))
    zeilen.append(("E3: Prüfrunde", f"Eine Prüfrunde im Lokalminimum bewertet {E.zahl(kandidaten_M(20))} Zugkandidaten (2-opt und Or-opt; einige führen auf dieselbe Tour) bei 20 Orten ({E.zahl(kandidaten_M(50))} bei 50), das sind {E.de(kandidaten_M(20) / konstruktion_K(20), 1)} Konstruktionen zu {konstruktion_K(20)}",
                   "`test_count.py::test_m_verschiedene_zuege`"))
    # E4
    def n_stern(gv, modus="greedy", netz="merkmal"):
        g = X.gesamtkosten(fr, netz, modus, 1, gv, True, "gleich", tab)
        return g
    teile = []
    for gv in ("neustart_std", "nn_mehrfach", "neustart_tuned", "fi_mehrfach"):
        g = n_stern(gv)
        teile.append(f"{X.variante_name(gv)}: " + (f"N* rund {E.potenz(g['nstar'])}" if g["nstar"] is not None else "nie"))
    g0 = n_stern("neustart_std")
    zeilen.append(("E4: Break-even, Merkmalsnetz Greedy (1 Tour)", (
        f"Training {E.tsd(g0['E'])} Kandidatenbewertungen (Vorwärtsanteil); bei gleicher mittlerer Lücke ({E.de(g0['q'])} %) in K " + "; ".join(teile) + f"; in O gegen jeden der acht Gegner nie (Einsatz des Netzes {E.zahl(g0['o_n'])} Operationen je Tour). "
        f"Die beiden „nie“ in K (eingestellter Gegner, Farthest Insertion) gelten nur in der gezählten Einheit: Farthest Insertion zählt {konstruktion_K(20)} Kandidatenbewertungen je Tour, bewertet real aber {_fi_real(20)} "
        f"({sum(range(2, 20))} Einfügepositionen und {sum(range(1, 19))} Auswahlvergleiche), und der bei 1 Tour eingestellte Gegner ist eine Farthest-Insertion-Tour; mit dem realen Aufwand läge N* bei rund {E.potenz(_nstar_real(n_stern("fi_mehrfach")))} (Größenordnung, in O weiter nie). "
        "N* ist nur eine Größenordnung, es reagiert stark auf das Gegnerbudget für diese Lücke; 95-%-Bootstrap über die Instanzen (unabhängige Prüfung, nicht in der Suite): "
        "1,0 bis 1,5·10^6 gegen 2-opt mit Neustarts (Standard), 0,7 bis 2,9·10^5 gegen Nächster Nachbar mit k Starts"), "`test_claims.py::test_befund_gesamtkosten`"))
    gz = X.gesamtkosten(fr, "zeiger", "greedy", 1, "nn_mehrfach", True, "gleich", tab)
    zeilen.append(("E4: Break-even, Zeigernetz Greedy gegen Nächster Nachbar mit k Starts", f"Training {E.tsd(gz['E'])} Kandidatenbewertungen, in O {E.potenz(gz['E_O'])} Operationen (Dreifaches der Vorwärtskosten, Annahme); "
                   f"N* rund {E.potenz(gz['nstar'])} in K (Größenordnung; 95-%-Bootstrap über die Instanzen, unabhängige Prüfung: 1,9 bis 7,5·10^5), in O nie", "`test_claims.py::test_befund_gesamtkosten`"))
    gg = X.gesamtkosten(fr, "merkmal", "mehrfach", 20, "anneal_tuned", True, "gitter", tab)
    zeilen.append(("E4: Gewinnschwelle gegen einen eingestellten Gegner (einziger endlicher Fall von 162)", (
        f"Gegen die eingestellten Gegner ist N* in 1 von 162 Fällen (2 Netze × 3 Familien × 9 Einsatzarten × 3 eingestellte Gegner) endlich: Merkmalsnetz, Gitter, {gg['c_n'] / konstruktion_K(20):.0f} Touren (Mehrfachstart, {E.zahl(gg['c_n'])} Kandidatenbewertungen) "
        f"gegen den eingestellten Simulated Annealing, N* rund {E.potenz(gg['nstar'])} (Größenordnung); der Gegner braucht dort {E.zahl(gg['c_g'])} Kandidatenbewertungen für die Lücke von {E.de(gg['q'], 2)} % und {E.de(gg['e_g'] / 1e6, 1)} Mio. Einstellkosten, "
        "gegen die beiden anderen eingestellten Gegner bleibt es dort „nie“, in O gegen alle drei"), "`test_claims.py::test_befund_gesamtkosten`"))
    if ausblick is None:
        ausblick = json.loads((Path(__file__).resolve().parent / "ngg_ausblick50.json").read_text(encoding="utf8"))
    z = {r["name"]: r for r in ausblick["zeilen"]}
    zeilen.append(("E5: Ausblick, 50 Orte (Vormessung, nicht neu gemessen; Gegner bei 50 Orten nicht abgestimmt)", E.verdict_ausblick(ausblick["instanzen"], z["Zeigernetz, Greedy (4 000 Schritte, 5 Gewichts-Seeds)"]["gap"], z["Nächster Nachbar"]["gap"], z["Farthest Insertion"]["gap"],
                                                                                                 z["Nächster Nachbar + 2-opt + Or-opt"]["gap"], z["Nächster Nachbar + 2-opt + Or-opt"]["K"], ausblick["exakt"]["bewiesen"])[1], "`test_claims.py::test_befund_ausblick`"))
    zeilen.append(("Exakter Löser bei 20 Orten", f"{E.zahl(held_karp_uebergaenge(20))} Übergänge je Instanz (etwa 235 930 Konstruktionen zu 190 Kandidatenbewertungen); Held-Karp gegen Aufzählung und CP-SAT geprüft", "`test_oracle_netz_gegen_gegner.py`"))
    return zeilen


def tabelle(zeilen) -> str:
    out = ["| Frage | Ergebnis | Test |", "|---|---|---|"]
    for f, e, t in zeilen:
        out.append(f"| {f} | {e} | {t} |")
    return "\n".join(out)
