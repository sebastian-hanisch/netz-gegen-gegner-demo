"""Verdikte (reine Funktionen) an handgesetzten Werten: Schwellen 0,25 und 0,10, jede Zahl im Text, Nullwächter (zu wenige Instanzen, nie, nicht erreicht), Leserichtung."""

import pytest

import ngg_constants as C
import ngg_evaluation as E


def test_zahlenformate():
    assert E.de(1.0) == "1,00" and E.de(-0.001) == "0,00" and E.de_vz(0.3) == "+0,30" and E.de_vz(-0.001) == "0,00" and E.zahl(44_826_662) == "44 826 662"
    assert E.tsd(190) == "190" and E.tsd(292_000) == "292 Tsd." and E.tsd(58_368_000) == "58,4 Mio." and E.potenz(424_174) == "4,2·10^5"


@pytest.mark.parametrize("v,lo,hi,erwartet", [
    (0.33, 0.08, 0.65, "netz"), (-0.09, -0.22, 0.01, "gleich"), (-6.18, -8.0, -4.0, "gegner"), (0.15, 0.05, 0.30, "klein"),
    (0.25, 0.01, 0.5, "netz"), (0.2499, 0.01, 0.5, "klein"), (-0.25, -0.5, -0.01, "gegner"), (0.0999, 0.01, 0.2, "gleich"), (0.1, 0.01, 0.2, "klein"),
    (0.5, -0.1, 1.0, "gleich"), (1.0, None, None, "zu_wenig")])
def test_klassen_an_den_marken(v, lo, hi, erwartet):
    assert E.klasse(v, lo, hi) == erwartet


def test_einstellung_klassen_und_zahlen():
    art, t = E.verdict_einstellung("neustart", 20, 12, 136_800, 1, 30, 18.48, 2.10, 14.59, 18.08)
    assert art == "success" and "senkt" in t and "20 Abstimmungsinstanzen (12 Einstellungen, 137 Tsd. Kandidatenbewertungen)" in t and "bei 1 Tour " in t
    assert "von 18,48 auf 2,10 %" in t and "+16,38 Punkte" in t and "[+14,59; +18,08]" in t and "30 Testinstanzen" in t
    assert E.verdict_einstellung("ils", 20, 8, 91_200, 8, 30, 1.0, 1.3, -0.5, -0.1)[0] == "warning"           # d = -0,30, Intervall unter 0: verschlechtert
    assert "verschlechtert" in E.verdict_einstellung("ils", 20, 8, 91_200, 8, 30, 1.0, 1.3, -0.5, -0.1)[1]
    assert "ändert nichts nachweisbar an" in E.verdict_einstellung("anneal", 20, 24, 1, 8, 30, 1.0, 0.95, -0.2, 0.3)[1]          # |d| < 0,10
    assert "ändert nichts nachweisbar an" in E.verdict_einstellung("anneal", 20, 24, 1, 8, 30, 1.0, 0.5, -0.2, 1.2)[1]           # Intervall mit 0
    assert "ändert wenig an" in E.verdict_einstellung("anneal", 20, 24, 1, 8, 30, 1.0, 0.8, 0.05, 0.4)[1]                      # 0,20 zwischen den Marken
    assert E.verdict_einstellung("neustart", 20, 12, 1, 32, 30, 0.149, 0.149, 0.0, 0.0, True)[1].startswith("Die Abstimmung wählt den Standard; eingestellt und Standard sind bei 32 Touren dasselbe Verfahren")
    assert E.verdict_einstellung("neustart", 20, 12, 1, 8, 2, 1.0, 0.5, None, None)[1].startswith("Zu wenige Instanzen für ein Urteil: 2")


def test_budget_leserichtung_und_zahlen():
    art, t = E.verdict_budget("merkmal", "gleich", 8, 1520, 378_339, "ILS (eingestellt)", -6.04, -7.0, -5.0, "gegner", -6.11, "gegner", 0, 0, 30, obergrenze=True)
    assert art == "warning" and "Bei 8 Touren (K = 1 520, O = 378 339)" in t and "6,04 Punkte hinter dem besten eingestellten Gegner (ILS (eingestellt)) [-7,00; -5,00]" in t
    assert "6,11 Punkte vor dem Netz" in t and "in 0 von 3 Familien (K) und in 0 von 3 (O)" in t and "Das Netz verliert schon in K." in t and "der Befund gilt erst recht" in t
    art, t = E.verdict_budget("zeiger", "cluster", 2, 380, 1, "A", 0.5, 0.2, 0.8, "netz", -3.0, "gegner", 1, 0, 30)
    assert art == "info" and "Die Antwort hängt an der Einheit: in K gewinnt das Netz, in O nicht." in t and "0,50 Punkte vor dem besten eingestellten Gegner" in t
    art, t = E.verdict_budget("zeiger", "gleich", 1, 190, 1, "A", 0.5, 0.2, 0.8, "netz", 0.4, "netz", 3, 3, 30)
    assert art == "success" and "Das Netz gewinnt, auch in O." in t
    assert "In K ist kein Unterschied belegt" in E.verdict_budget("zeiger", "gleich", 1, 190, 1, "A", 0.0, -0.2, 0.2, "gleich", 0.0, "gleich", 0, 0, 30)[1]
    assert E.verdict_budget("zeiger", "gleich", 1, 190, 1, "A", 0.5, 0.2, 0.8, "netz", 0.4, "netz", 3, 3, 2)[1].startswith("Zu wenige Instanzen")
    assert "besten Gegner (" in E.verdict_budget("zeiger", "gleich", 1, 190, 1, "A", 0.5, 0.2, 0.8, "netz", 0.4, "netz", 3, 3, 30, eingestellt=False)[1]


def test_kontrolle_saetze_und_zahlen():
    art, t = E.verdict_kontrolle(190, 1.81, 14.41, 6.42, "merkmal", 10, 5, "netz", "gegner", 185.09, 0.36)
    assert art == "warning" and "Farthest Insertion 1,81 %, der Nächste Nachbar 14,41 %, das Merkmalsnetz 6,42 %" in t and "Mittel über 10 Instanzen und 5 Gewichts-Seeds" in t
    assert "schlägt den Nächsten Nachbarn und verliert gegen Farthest Insertion" in t and "185,09 % über dem Optimum" in t and "0,36 %" in t
    mehr = {"K": 3800, "netz": 0.91, "nn_n": 4.38, "fi_n": 0.16, "kl_nn": "netz", "kl_fi": "gegner"}
    t2 = E.verdict_kontrolle(190, 1.81, 14.41, 6.42, "merkmal", 10, 5, "netz", "gegner", 185.09, 0.36, mehr)[1]
    assert "Mit n Touren (3 800 Kandidatenbewertungen) erreicht das Netz 0,91 %" in t2 and "die Verbesserung kostet alle gleich viel" in t2
    assert E.verdict_kontrolle(190, 2.0, 14.0, 1.0, "zeiger", 10, 5, "netz", "netz", 1.0, 0.1)[0] == "success"
    assert "ist von Farthest Insertion nicht unterscheidbar" in E.verdict_kontrolle(190, 2.0, 14.0, 2.0, "zeiger", 10, 5, "netz", "gleich", 1.0, 0.1)[1]
    assert E.verdict_kontrolle(190, 2.0, 14.0, 2.0, "zeiger", 2, 5, "netz", "gleich", 1.0, 0.1)[1].startswith("Zu wenige")


def test_gesamtkosten_nie_nstern_und_nicht_erreicht():
    art, t = E.verdict_gesamtkosten("merkmal", 182_400_000, "2-opt mit Neustarts (eingestellt)", 7.04, 30, 190, 190, 136_800, None, 47_642, 1520, None, "schon_am_anfang")
    assert art == "warning" and "nie aus (Einsatz je Instanz 190 gegen 190 K, Einstellkosten des Gegners 137 Tsd. K); in O nie (Einsatz 47 642 gegen 1 520 O)" in t
    assert "Der Gegner erreicht 7,04 % mit höchstens so vielen Kandidatenbewertungen wie das Netz bei gleicher Lücke." in t and "Training nur Vorwärtsanteil in K" in t and "des Merkmalsnetzes" in t
    art, t = E.verdict_gesamtkosten("zeiger", 182_400_000, "Nächster Nachbar mit k Starts", 9.46, 30, 190, 1267, 0.0, 169_429, 246_384, 10_136, None, "ok")
    assert art == "info" and "erst nach N* = 169 429 gelösten Instanzen" in t and "Einsatz je Instanz 190 gegen 1 267 K" in t and "Einstellkosten" not in t
    art, t = E.verdict_gesamtkosten("zeiger", 1e8, "A", 1.0, 30, 190, 900, 0.0, 500, 1, 7200, None)
    assert art == "success" and "erst nach N* = 500 gelösten Instanzen" in t                      # N* <= 10^3
    art, t = E.verdict_gesamtkosten("merkmal", 1e8, "ILS (eingestellt)", 0.5, 30, 3800, None, 0.0, None, 1, None, None, "nicht_erreicht", 0.01)
    assert art == "info" and "nicht" in t and "kleinste gemessene Lücke 0,01 %" in t and "nicht darüber hinaus fortgesetzt" in t and "N*" not in t


def test_ausblick_zahlen_gleich_der_datei():
    import json
    from pathlib import Path

    aus = json.loads((Path(__file__).resolve().parent.parent / "ngg_ausblick50.json").read_text(encoding="utf8"))
    z = {r["name"]: r for r in aus["zeilen"]}
    art, t = E.verdict_ausblick(200, 19.72, 22.28, 5.61, 2.19, 37_204, 182)
    assert art == "info" and "19,72 %" in t and "2,56 Punkte unter dem Nächsten Nachbarn (22,28 %)" in t and "14,11 Punkte über Farthest Insertion (5,61 %)" in t and "2,19 % mit 37 204" in t and "182 von 200" in t
    assert z["Zeigernetz, Greedy (4 000 Schritte, 5 Gewichts-Seeds)"]["gap"] == 19.72 and z["Nächster Nachbar"]["gap"] == 22.28 and z["Farthest Insertion"]["gap"] == 5.61
    assert z["Nächster Nachbar + 2-opt + Or-opt"]["gap"] == 2.19 and z["Nächster Nachbar + 2-opt + Or-opt"]["K"] == 37_204 == 1225 + 35_979 and aus["exakt"]["bewiesen"] == 182


def test_rangtest_zeile():
    assert "kleinste erreichbare p-Wert 0,0625 (2/2^5)" in E.rangtest_zeile(5, 6, 0.5, [], 0.01)
    z = E.rangtest_zeile(30, 6, 1e-24, [("A", 0.0001, 1e-9), ("B", 0.2, 1e-9)], 0.01)
    assert "Friedman über 6 Verfahren und 30 Instanzen" in z and "A: p = 0,0001 (unter dem Niveau)" in z and "B: p = 0,2000." in z and "Niveau nach Bonferroni 0,0100" in z


def test_kein_verbotenes_wort_in_den_texten():
    import ngg_texts as TX

    alles = " ".join([TX.TITEL, TX.EINLEITUNG, TX.GRENZEN, TX.SO_RECHNET_NOTE, TX.WEITERLESEN, TX.QUELLEN] + [" ".join(map(str, z)) for z in TX.SO_RECHNET])
    import re

    assert not re.search(r"b(trägt|tragen|tragend)b", alles)
    for verboten in ("TLA", "Schwanz", "Saatwert", "Konfiguration", "Parameterwahl", "Verfahrenswahl", "Wahlregeln", "läuft lokal", "—", "Fairer Vergleich"):
        assert verboten not in alles, verboten
    assert C.GEGNER_NAMEN["neustart"] == "2-opt mit Neustarts"
