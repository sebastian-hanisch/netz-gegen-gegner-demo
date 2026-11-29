# Das Netz gegen eingestellte Gegner: was kostet das Training? – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-netz-gegen-gegner-demo.streamlit.app/)** -->

Letztes Stück der Linie **„Neuronale kombinatorische Optimierung erklärt“** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vorgänger sind die Stücke `zeigernetz-demo`,
`basislinie-lernen-demo`, `zugwahl-lernen-demo`, `rechnen-beim-einsatz-demo` und `netz-fremde-instanzen-demo` (noch ohne Live-Link). Vehikel: eine **Rundtour** mit 20 Orten (drei erzeugte Familien: gleichverteilt, Cluster, Gitter;
30 Testinstanzen je Familie). Zwei kleine Netze (Zeigernetz mit 12 480 Parametern, Merkmalsnetz mit 145 Parametern; beide auf gleichverteilten Instanzen mit 20 Orten trainiert) stehen als **vorgerechnete Tabelle** gegen drei
**eingestellte Gegner** (2-opt mit Neustarts, Or-opt mit Iterated Local Search, Simulated Annealing), drei Kontrollgegner (Nächster Nachbar, Farthest Insertion, Zufallstour) und den exakten Löser. Das Training des Netzes
kommt als dritter Posten dazu und wird gegen die Zahl gelöster Instanzen gerechnet.

Keine Neuheitsaussage: dass Netze unter gleichen Bedingungen hinter klassische Löser fallen, auch bei kleinen gleichverteilten Instanzen, und dass das Einstellen der Gegner ihre Lücke deutlich senkt, zeigen Liu, Zhang, Tang und Yao 2022 (Stufe V: Volltext gelesen; die Gegner laufen dort überwiegend mit Standardparametern, Abschnitt II, IV und
Zusammenfassung); für Leitlinien des Vergleichs (beste verfügbare Gegner, gepaarter Wilcoxon-Test mit Bonferroni-Korrektur, Konvergenzprofile) steht Accorsi, Lodi und Vigo (Stufe A: Zusammenfassung der Seite, nicht Volltext); Farthest
Insertion mit 2,36 % bei 20 Orten steht bei Kool u. a. 2019 (Stufe V, Tabelle 1). Nicht gelesene Quellen werden nicht zitiert.

## Kernfrage

**Bei einer Konstruktion (190 Kandidatenbewertungen, Zählung in K) schlägt das Netz den Nächsten Nachbarn ab Ort 0 (Merkmalsnetz in 3, Zeigernetz in 2 von 3 Familien; im Cluster ist das Zeigernetz gleich gut, das Merkmalsnetz nur knapp vorn). Or-opt + ILS und Simulated Annealing in Standardeinstellung liefern bei diesem Budget in allen gemessenen Zellen dieselbe Tour wie der Nächste Nachbar, weil der Start das Budget aufbraucht; 2-opt mit Neustarts beginnt mit einer Zufallstour. Mit mehr Starts holt der Nächste Nachbar auf. Das Netz schlägt nicht das klassische Einfügeverfahren
(Farthest Insertion) bei gleicher Zahl Kandidatenbewertungen, und gegen die auf anderen Instanzen eingestellten Gegner liegt es in dieser Messung in 0 von 24 Zellen vorn (3 Familien × 8 Budgets, beide Netze).** In groben Operationen liegt es in 0 von 24 Zellen vorn, auch gegen die Standard-Gegner;
das Training (182,4 Millionen Kandidatenbewertungen als Untergrenze) zahlt sich in der gemessenen Größe gegen die eingestellten Gegner und gegen Farthest Insertion nicht aus, weil diese dieselbe mittlere Lücke in der gezählten Einheit mit höchstens so vielen Kandidatenbewertungen je Instanz erreichen wie das Netz (bei 1 Tour ist der eingestellte Gegner eine Farthest-Insertion-Tour). Das „nie“ hängt damit an der Zählregel: Farthest Insertion zählt wie der Nächste Nachbar 190 Kandidatenbewertungen je Konstruktion, bewertet aber real etwa 360 (189 Einfügepositionen und 171 Auswahlvergleiche, der Ort mit dem größten Abstand zur bisherigen Tour); mit dem realen Aufwand läge die Gewinnschwelle bei rund 1,1·10^6 Touren (in O weiter nie). Gegen einen eingestellten Gegner endlich ist sie nur in einem von 162 Fällen: Merkmalsnetz, Gitter, 20 Touren (Mehrfachstart), eingestellter Annealing, N* rund 2,7·10^5. Auch bei doppeltem Budget des Netzes (2 Touren gegen einen Start) liegt das Netz in 5 von 6 Zellen (2 Netze × 3 Familien) hinter Farthest Insertion und in einer gleichauf (Merkmalsnetz, Gitter). Die Befunde gelten für die genannten Voraussetzungen: Rundtour, 20 Orte, eigene Umsetzungen,
einfachste lokale Suche ohne Don't-look-Bits, Netze mit 145 beziehungsweise 12 480 Parametern, die auf gleichverteilten Instanzen trainiert und nicht ausgelernt sind; die absoluten Lücken gelten für diese 30 Testinstanzen je Familie, fünf Gewichts-Seeds der Netze sind gemittelt (Merkmalsnetz bei 1 Tour: Lücke 6,3 bis 7,7 % je Gewichts-Seed), und diese Streuung geht in keinen Test ein. Das ist weder ein „Netze taugen nichts“ noch ein „Netze schlagen alles“.

## Modell

Gezählt wird in **Kandidatenbewertungen (K)**: eine Konstruktion kostet n (n − 1) / 2 = 190, eine Zufallstour 1, ein Kick 1, ein bewerteter Zug der lokalen Suche 1; eine volle Prüfrunde im Lokalminimum bewertet alle
M(n) = n (11 n − 35) / 2 Zugkandidaten von 2-opt und Or-opt (1 850 bei 20 Orten, 12 875 bei 50; einige führen auf dieselbe Tour; Segmente der Länge 1 zählen nur einmal, nicht doppelt wie in der früheren Vormessung). In **groben Operationen (O)** kostet ein
klassischer Kandidat 8 (Annahme), eine Netz-Tour 246 384 (Zeigernetz) beziehungsweise 47 642 (Merkmalsnetz). **K begünstigt das Netz, O benachteiligt es**; die Antwort hängt an der Einheit, und beide stehen nebeneinander. Das
**Training** (Schritte × Batch × Touren: Zeigernetz 8 000 × 120, Merkmalsnetz 3 750 × 256, jeweils 960 000 Touren, 182,4 Millionen Kandidatenbewertungen nur als Vorwärtsanteil, also eine Untergrenze) steht getrennt als dritter Posten. Zeit ist kein
Befund. Formeln, Break-even und Klassen stehen im 📐-Expander der App.

## Methodik

* **Wahrheit:** Held-Karp (Teilmengenrechnung) für alle 90 Testinstanzen und die 20 Abstimmungsinstanzen; gegen Aufzählung (bis 8 Orte) und CP-SAT (12 Orte) geprüft.
* **Gegner (eigene Umsetzungen):** der **Abstieg** ist die klassische Fassung (2-opt-Durchläufe vor Or-opt, der Durchlauf geht hinter dem angenommenen Zug weiter, erste Verbesserung); ein Abstieg, der nach jedem Zug die Liste von vorn
  beginnt, wäre als Gegner ein Strohmann (Messung aus Stück 3: 54,9 statt 4,2 % bei 512 Kandidatenbewertungen, hier nicht neu gerechnet). Der Lauf bucht sein Budget vollständig (ein nicht mehr bezahlbarer Schritt wird nicht ausgeführt). 2-opt mit Neustarts, Or-opt + ILS (Doppelbrücke als Kick), Simulated Annealing (Metropolis,
  geometrische Abkühlung über das Budget).
* **Einstellung:** je Gegner ein festes Raster (2-opt mit Neustarts 12 Einstellungen: Startlösung × Nachbarschaft × Nachbarliste; ILS 8: Kick × Nachbarliste × Start; Annealing 24: T0 × Tend × Anteil Or-opt-Züge × Start), gewählt je Budget auf
  20 anderen, gleichverteilten Instanzen mit 3 Läufen je Einstellung; der Standard bleibt bei einem Unterschied unter 0,10 Punkten. Nachbarliste: nur Züge, deren neue Kanten mindestens eine Verbindung zu einem der 8
  nächsten Nachbarn enthalten, werden bewertet und gezählt. Die Einstellkosten (Einstellungen × Instanzen × Läufe × Budget) stehen als eigener Posten. Die Raster sind verschieden groß (12 / 8 / 24), das ILS-Raster wurde nach Sicht auf die Abstimmungsdaten verkleinert (Achse „Annahme“ gestrichen), und das Netz wurde nicht eingestellt, nur trainiert.
* **Vergleich:** gepaarter Unterschied Gegner minus Netz je Instanz, Bootstrap-Intervall (SplitMix64), Klassen nach den Marken 0,25 und 0,10 Prozentpunkte; Friedman-Test über alle Verfahren der Zelle und Wilcoxon (exakt) Netz gegen je einen
  Gegner mit Bonferroni-Niveau (je Zelle, nicht über die 24 Zellen und 2 Netze); die Zählung „in x von 24 Zellen“ beruht auf den Bootstrap-Klassen, nicht auf den Rangtests; Einheit der Tests ist der Instanzmittelwert (Gegner über die Zufalls-Seeds, Netz über die Gewichts-Seeds gemittelt); eigene Umsetzungen, `scipy` nur als Gegenprobe in den Tests. In O bekommt der Gegner O / 8 Kandidatenbewertungen (zwischen den Stützstellen ln-linear interpoliert, über 24 320 nicht fortgesetzt).
* **Mehrfachstart:** Nächster Nachbar und Farthest Insertion mit k Starts nutzen höchstens die n = 20 Startorte; bei 32 und 128 Touren ändert sich ihre Lücke nicht mehr, das Budget wird nominal gebucht. Die Gegnerkurve (mittlere Lücke über das Budget) wird vor dem Umkehren zur Budgetfunktion c_G(q) zu einer monoton fallenden gemacht (laufendes Minimum der Lücke).
* **Messung:** 3 Familien × 8 Budgets × 8 Varianten × 10 Zufalls-Seeds × 30 Instanzen (`ngg_frozen.json`, 0,6 MB), erzeugt von `tools/ngg_make_frozen.py` in Stufen, ein Prozess, rund drei Minuten auf dem Entwicklungsrechner; ein Test rechnet einen
  Ausschnitt als Band (0,5 Prozentpunkte) neu. Die Netz-Tabellen (fünf Gewichts-Zufalls-Seeds × 30 Instanzen) stammen aus dem Export von Stück 3 (`tools/ngg_import_netz.py`, `instanz_hash` gegen die erzeugten Instanzen geprüft).
* **Zufall:** SplitMix64 einheitlich (`ngg_rng.py`, vektorisiert `ngg_rngvec.py`), kein `numpy.random`.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stammen aus `ngg_frozen.json`, `ngg_netz.json` und `ngg_ausblick50.json` und werden in `tests/test_claims.py` wortgleich neu gerechnet.

<!-- BEFUNDE-ANFANG -->
| Frage | Ergebnis | Test |
|---|---|---|
| E1: Sind die Gegner eingestellt? 2-opt mit Neustarts, 1 Tour | Die Einstellung von 2-opt mit Neustarts auf 20 Abstimmungsinstanzen (12 Einstellungen, 137 Tsd. Kandidatenbewertungen) senkt die mittlere Lücke bei 1 Tour auf den 30 Testinstanzen von 18,48 auf 2,10 % (+16,38 Punkte, Intervall [+14,59; +18,08]). Bei 1 Tour wählt die Abstimmung für alle drei Gegner Farthest Insertion als Startlösung: der eingestellte Gegner ist dort eine Farthest-Insertion-Tour, und der Gewinn der Einstellung ist der Wechsel der Startlösung, keine feine Einstellung. | `test_claims.py::test_befund_einstellung` |
| E1: Or-opt + ILS, 8 Touren | Die Einstellung von Or-opt + ILS auf 20 Abstimmungsinstanzen (8 Einstellungen, 730 Tsd. Kandidatenbewertungen) senkt die mittlere Lücke bei 8 Touren auf den 30 Testinstanzen von 1,01 auf 0,07 % (+0,94 Punkte, Intervall [+0,38; +1,62]). Auf 60 frischen gleichverteilten Instanzen (unabhängige Prüfung, nicht in der Suite) fiel die Wirkung bei 8 Touren kleiner aus: +0,33 Punkte mit Null im Intervall; die Richtung ist belegt, die Größe nicht. | `test_claims.py::test_befund_einstellung` |
| E1: Simulated Annealing, 8 Touren | Die Einstellung von Simulated Annealing auf 20 Abstimmungsinstanzen (24 Einstellungen, 2,2 Mio. Kandidatenbewertungen) senkt die mittlere Lücke bei 8 Touren auf den 30 Testinstanzen von 1,36 auf 0,61 % (+0,74 Punkte, Intervall [+0,33; +1,19]). | `test_claims.py::test_befund_einstellung` |
| E1: 2-opt mit Neustarts, 32 Touren | Die Abstimmung wählt den Standard; eingestellt und Standard sind bei 32 Touren dasselbe Verfahren (2-opt mit Neustarts). | `test_claims.py::test_befund_einstellung` |
| E1: Raster und Einstellkosten | Raster 12 / 8 / 24 Einstellungen (2-opt / ILS / Annealing), je Budget auf 20 Instanzen mit 3 Läufen gewählt; Einstellkosten des 2-opt-Gegners bei 1 Tour 136 800 Kandidatenbewertungen, bei 128 Touren 17 510 400 | `test_claims.py::test_befund_raster` |
| E1: Tote Rasterachse | Die Achse „Annahme“ der ILS (Schwelle bis 1 % über der besten Länge gegen „nicht schlechter“) änderte in der Standard-Einstellung der ILS in 0 von 480 Zellen der Abstimmung und in 1 von 1 280 Zellen auf anderen Zufalls-Seeds etwas und wurde gestrichen. Über alle 8 Einstellungen des ILS-Rasters änderte sie bei Budgets bis 24 320 Kandidatenbewertungen in 0 von 3 840 Zellen (8 Einstellungen × 20 Instanzen × 3 Läufe × 8 Budgets) etwas (unabhängige Prüfung, nicht in der Suite); bei 20 Orten kostet jeder Abstieg mindestens eine Prüfrunde, darum bleiben je Lauf im Mittel höchstens rund 9 Kicks (bei 1 520 Kandidatenbewertungen keiner, bei 6 080 im Mittel 1,7, bei 24 320 im Mittel 9,2 mit 6 bis 11 je Lauf; Nachzählung der unabhängigen Prüfung, nicht in der Suite), die Achse hat in diesem Bereich wenig Gelegenheit zu wirken; über 24 320 Kandidatenbewertungen hinaus ist sie nicht geprüft. | `test_search.py::test_ils_schwelle_aendert_in_den_abstimmungszellen_nichts`, `test_claims.py::test_befund_tote_achse` |
| E2: Zeigernetz gegen die Gegner, K und O | Das Zeigernetz schlägt den besten eingestellten Gegner in 0 von 24 Zellen (3 Familien × 8 Budgets) in K und in 0 von 24 in O; den besten Standard-Gegner in 2 von 24 in K (nur bei 1 Tour) und in 0 von 24 in O. | `test_claims.py::test_befund_budget` |
| E2: Merkmalsnetz gegen die Gegner, K und O | Das Merkmalsnetz schlägt den besten eingestellten Gegner in 0 von 24 Zellen (3 Familien × 8 Budgets) in K und in 0 von 24 in O; den besten Standard-Gegner in 3 von 24 in K (nur bei 1 Tour) und in 0 von 24 in O. | `test_claims.py::test_befund_budget` |
| E2: Kipppunkt (erstes k aus 2, 3, 4, 6, 8, bei dem ein Gegner das Netz schlägt; 2 Netze × 3 Familien) | gegen die eingestellten Gegner bei k = 2 in 6 von 6 Zellen; gegen die Standard-Gegner bei k = 2 in 5 von 6 Zellen, bei k = 4 in 1 von 6 Zellen | `test_claims.py::test_befund_budget` |
| E3: Eine Konstruktion, Merkmalsnetz, gleichverteilt | Mit 190 Kandidatenbewertungen je Instanz erreicht Farthest Insertion 2,15 %, der Nächste Nachbar 14,58 %, das Merkmalsnetz 7,04 % (Mittel über 30 Instanzen und 5 Gewichts-Seeds); das Netz schlägt den Nächsten Nachbarn und verliert gegen Farthest Insertion. Eine Zufallstour liegt im Mittel 171,40 % über dem Optimum; nach Verbesserung bis zum Lokalminimum sind es 0,36 %. | `test_claims.py::test_befund_kontrolle` |
| E3: Referenzzeile, 300 gleichverteilte Instanzen | Farthest Insertion 2,56 %, Nächster Nachbar 17,46 %, Zufallstour 175,0 %; nach Verbesserung bis zum Lokalminimum 0,331 % (Farthest Insertion, 2 302 Zugauswertungen), 0,484 % (Nächster Nachbar, 2 775), 0,412 % (Zufallstour, 3 041) | `test_claims.py::test_befund_kontrolle` |
| E3: Prüfrunde | Eine Prüfrunde im Lokalminimum bewertet 1 850 Zugkandidaten (2-opt und Or-opt; einige führen auf dieselbe Tour) bei 20 Orten (12 875 bei 50), das sind 9,7 Konstruktionen zu 190 | `test_count.py::test_m_verschiedene_zuege` |
| E4: Break-even, Merkmalsnetz Greedy (1 Tour) | Training 182,4 Mio. Kandidatenbewertungen (Vorwärtsanteil); bei gleicher mittlerer Lücke (7,04 %) in K 2-opt mit Neustarts (Standard): N* rund 1,2·10^6; Nächster Nachbar mit k Starts: N* rund 1,7·10^5; 2-opt mit Neustarts (eingestellt): nie; Farthest Insertion mit k Starts: nie; in O gegen jeden der acht Gegner nie (Einsatz des Netzes 47 642 Operationen je Tour). Die beiden „nie“ in K (eingestellter Gegner, Farthest Insertion) gelten nur in der gezählten Einheit: Farthest Insertion zählt 190 Kandidatenbewertungen je Tour, bewertet real aber 360 (189 Einfügepositionen und 171 Auswahlvergleiche), und der bei 1 Tour eingestellte Gegner ist eine Farthest-Insertion-Tour; mit dem realen Aufwand läge N* bei rund 1,1·10^6 (Größenordnung, in O weiter nie). N* ist nur eine Größenordnung, es reagiert stark auf das Gegnerbudget für diese Lücke; 95-%-Bootstrap über die Instanzen (unabhängige Prüfung, nicht in der Suite): 1,0 bis 1,5·10^6 gegen 2-opt mit Neustarts (Standard), 0,7 bis 2,9·10^5 gegen Nächster Nachbar mit k Starts | `test_claims.py::test_befund_gesamtkosten` |
| E4: Break-even, Zeigernetz Greedy gegen Nächster Nachbar mit k Starts | Training 182,4 Mio. Kandidatenbewertungen, in O 7,1·10^11 Operationen (Dreifaches der Vorwärtskosten, Annahme); N* rund 3,5·10^5 in K (Größenordnung; 95-%-Bootstrap über die Instanzen, unabhängige Prüfung: 1,9 bis 7,5·10^5), in O nie | `test_claims.py::test_befund_gesamtkosten` |
| E4: Gewinnschwelle gegen einen eingestellten Gegner (einziger endlicher Fall von 162) | Gegen die eingestellten Gegner ist N* in 1 von 162 Fällen (2 Netze × 3 Familien × 9 Einsatzarten × 3 eingestellte Gegner) endlich: Merkmalsnetz, Gitter, 20 Touren (Mehrfachstart, 3 800 Kandidatenbewertungen) gegen den eingestellten Simulated Annealing, N* rund 2,7·10^5 (Größenordnung); der Gegner braucht dort 4 445 Kandidatenbewertungen für die Lücke von 0,73 % und 6,4 Mio. Einstellkosten, gegen die beiden anderen eingestellten Gegner bleibt es dort „nie“, in O gegen alle drei | `test_claims.py::test_befund_gesamtkosten` |
| E5: Ausblick, 50 Orte (Vormessung, nicht neu gemessen; Gegner bei 50 Orten nicht abgestimmt) | Bei n = 50 liegt das Zeigernetz (4 000 Schritte, 5 Gewichts-Seeds, 19,72 %) bei 1 225 Kandidatenbewertungen 2,56 Punkte unter dem Nächsten Nachbarn (22,28 %) und 14,11 Punkte über Farthest Insertion (5,61 %); Nächster Nachbar + 2-opt + Or-opt erreicht 2,19 % mit 37 204 Kandidatenbewertungen. Ein exakter Löser beweist 182 von 200 Instanzen als optimal. | `test_claims.py::test_befund_ausblick` |
| Exakter Löser bei 20 Orten | 44 826 662 Übergänge je Instanz (etwa 235 930 Konstruktionen zu 190 Kandidatenbewertungen); Held-Karp gegen Aufzählung und CP-SAT geprüft | `test_oracle_netz_gegen_gegner.py` |
<!-- BEFUNDE-ENDE -->

## Ehrliche Grenzen

* **Rundtour, 20 Orte** (drei Familien, 30 Testinstanzen je Familie), 50 Orte nur als Tabelle; eigene Umsetzungen; Zeitfenster und Kapazitäten kommen nicht vor.
  Die absoluten Lücken gelten für diese 30 Testinstanzen je Familie, die wohl etwas leichter sind als der Schnitt (Farthest Insertion 2,15 gegen 2,56 % auf 300 gleichverteilten Instanzen; beim Nächsten Nachbarn ist der Unterschied mit allen 20 Startorten klein: auf den 30 Instanzen 14,58 % ab Ort 0, aber 17,01 % mit allen 20 Startorten, gegen 17,46 % ab Ort 0 auf den 300; der Wert 14,58 % ist ein günstiger Startort, kein Beleg für leichtere Instanzen); gepaarte Unterschiede sind davon weniger betroffen.
* **Die Netze sind klein** (145 und 12 480 Parameter), auf gleichverteilten Instanzen mit 20 Orten trainiert und im Training nicht ausgelernt; Aussagen gelten für diese Netze, nicht für größere Modelle mit mehr Training.
  Cluster und Gitter sind für beide Netze fremde Familien.
* **Die Gegner sind einfach:** kein Lin-Kernighan, keine Don't-look-Bits, Nachbarlisten nur als Rasterachse; Einstellung nur auf 20 gleichverteilten Abstimmungsinstanzen mit je 3 Läufen, angewendet auf Cluster und Gitter.
  Der „beste Gegner je Zelle“ ist auf den Testinstanzen gewählt (günstig für die Gegner). Die Raster der Gegner sind verschieden groß (12 / 8 / 24), das ILS-Raster wurde nach Sicht auf die Abstimmungsdaten verkleinert, und das Netz wurde nicht eingestellt, nur trainiert.
* **Kandidatenbewertungen begünstigen das Netz, grobe Operationen benachteiligen es** (Annahme 8 Operationen je Delta; belastbar auf Zehnerpotenzen, nicht auf Prozent). Farthest Insertion zählt wie der Nächste Nachbar 190 Kandidatenbewertungen, bewertet real aber etwa doppelt so viele; in K ist dieser Kontrollgegner damit zu niedrig gezählt: er bekommt real etwa doppelt so viel Arbeit, wie die Zählung ausweist, und der Vergleich fällt für das Netz ungünstiger aus, als es gleicher Aufwand wäre. Die Aussage „nie“ (Gewinnschwelle) gegen Farthest Insertion und gegen den bei 1 Tour mit Farthest Insertion startenden eingestellten Gegner hängt an dieser Zählregel: mit dem realen Aufwand von rund 360 läge N* bei rund 1,1·10^6. Zeit ist kein Befund.
* **Das Break-even gilt für gleiche mittlere Lücke**, nicht für gleiche Lücke auf jeder Instanz; Training nur als Vorwärtsanteil in K und als Dreifaches der Vorwärtskosten in O (Annahme); die Einstellkosten des Gegners
  sind gezählt (Raster mal Abstimmungsinstanzen mal Läufe mal Budget); die Gegnerkurve ist vor dem Umkehren zu einer monoton fallenden gemacht (laufendes Minimum der Lücke über das Budget), zwischen den Stützstellen ln-linear interpoliert und nie darüber hinaus fortgesetzt. N* ist nur eine Größenordnung: es reagiert stark auf das Budget, das der Gegner für die Lücke braucht.
* **Die exakte Wahrheit** gilt bei 20 Orten (Held-Karp); bei 50 Orten beweist ein exakter Löser 182 von 200 Instanzen (Vormessung).
* **Nutzen im Betrieb** wird nicht behauptet; keine GPU, keine Cloud-Zeit gemessen.

## Befunde und Korrekturen gegenüber der Vormessung

Die Vormessung (frühere Messreihen mit dem numpy-Zufallsstrom, 20 Instanzen je Zelle, **ohne Einfügeverfahren als Gegner**) war eine Erwartung. Neu gemessen mit SplitMix64, 30 Testinstanzen je Familie und 10 Zufalls-Seeds der Gegner:

| Größe | Vormessung | Neumessung (Bau dieser Demo) |
|---|---|---|
| Farthest Insertion, 20 Orte gleichverteilt, 190 Kandidatenbewertungen (300 Instanzen) | 2,44 % | 2,56 % |
| Nächster Nachbar, 300 Instanzen | 17,40 % | 17,46 % |
| Zufallstour im Mittel, 300 Instanzen | 175 % | 175,0 % |
| Netz Greedy, Merkmalsnetz / Zeigernetz (30 Testinstanzen; Tabelle aus Stück 3) | 8,6 / 9,8 % (300 Instanzen) | 7,04 / 9,46 % (die 30 Instanzen sind wohl etwas leichter: Farthest Insertion 2,15 gegen 2,56 % auf 300; der Nächste Nachbar liegt ab Ort 0 bei 14,58 %, mit allen 20 Startorten bei 17,01 %, auf den 300 ab Ort 0 bei 17,46 %: 14,58 % ist ein günstiger Startort) |
| Netz schlägt den Nächsten Nachbarn bei 1 Tour | in 3 Familien, Cluster knapp | Merkmalsnetz in 3 von 3 Familien, Zeigernetz in 2 von 3 (Cluster: gleich gut) |
| Netz schlägt Farthest Insertion bei 1 Tour | nein | nein: der Gegner schlägt das Netz in 3 von 3 Familien (beide Netze) |
| Kipppunkt gegen eingestellte Gegner | k = 2 bis 8 | k = 2 (bei 1 Tour liegt das Netz schon hinter ihnen) |
| Annealing eingestellt gegen Standard ab 8 Touren | schlechter | **besser** bei 8 Touren (0,61 gegen 1,36 %), identisch bei 32 (Standard gewählt); das Raster hat hier die Startachse |
| Or-opt + ILS eingestellt gleich Standard | in 24 von 24 Zellen | **nicht gleich** auf den 30 Testinstanzen: 0,07 gegen 1,01 % bei 8 Touren (auf frischen Instanzen fiel der Unterschied kleiner aus, siehe E1); nur die Achse „Annahme“ ist tot (0 von 480 Zellen der Abstimmung, 1 von 1 280 auf anderen Zufalls-Seeds, in der Standard-Einstellung der ILS) und gestrichen |
| Netz gegen den Standard-Gegner bei 2 Touren auf dem Gitter | vorn (+2,6 Punkte) | gleich gut (+0,88 Punkte, Intervall [−0,61; +2,27]) |
| Prüfrunde, Held-Karp-Übergänge | 1 850 / 12 875; 44 826 662 | exakt gleich |
| N* gegen 2-opt-Neustarts (Merkmalsnetz, 1 Tour, K) | 4,2·10^5 | rund 1,2·10^6 gegen den Standard-Gegner (Größenordnung); gegen den eingestellten nie in der gezählten Einheit (er startet bei 1 Tour mit Farthest Insertion, das mit 190 gezählt wird, real etwa 360; mit dem realen Aufwand läge N* bei rund 1,1·10^6) |
| N* gegen Nächster Nachbar mit Mehrfachstart | 4,2·10^4 | rund 1,7·10^5 (Größenordnung) |
| N* gegen Farthest Insertion; in O gegen jeden Gegner | nie; nie | nie in der gezählten Einheit (Farthest Insertion zählt 190, real etwa 360, dann rund 1,1·10^6); nie |
| Einstellkosten des Gegners (Plan: M2-Raster mit 4 Stufen) | 7,7 / 23,1 Millionen | je Budget 12 × 20 × 3 × Budget: 136 800 bei 1 Tour bis 17,5 Millionen bei 128 Touren; über alle 8 Budgets 25,2 (2-opt), 16,8 (ILS), 50,3 Millionen (Annealing) |
| O der Gegner nach Q5 | 400 / 1 600 (Nächster Nachbar / Farthest Insertion, n² und 4 n²) | 1 520 je Konstruktion (8 je Kandidat, Konvention der Linie) |

**Was sich verschoben hat:** die Reihenfolge Netz < Nächster Nachbar < Farthest Insertion blieb; verschoben haben sich der Annealing- und der ILS-Befund (das Raster ist größer und enthält die Startlösung als Achse), die Zahl N*
(die Standard-Gegner starten mit einer Zufalls- oder Nächster-Nachbar-Tour, der eingestellte mit Farthest Insertion) und der Vorsprung des Netzes auf dem Gitter. Das Zeigernetz gegen eingestellte Gegner war vorher nirgends gemessen; es
verhält sich wie das Merkmalsnetz (0 von 24 Zellen in K).

## Tests

**311 Tests** in 21 Testdateien (grün, rund zwei Minuten mit einem Prozess und einem BLAS-Thread; zwei davon als `slow` markiert):

* **Kern:** `test_count.py`, `test_moves.py` (Zugmenge M(n), Delta gegen volle Neuberechnung jedes Zugs, Vergleich mit der Zugmenge aus Stück 4), `test_construct.py`, `test_search.py` (Abstieg gegen zweite Umsetzung in reinem Python, Budget vollständig gebucht, Lokalminimum auf zwei Wegen, Nachbarliste, Annealing-Annahmerate), `test_tune.py`, `test_stats.py`, `test_costs.py` (Break-even auf drei Wegen).
* **Orakel:** `test_oracle_netz_gegen_gegner.py` (Held-Karp gegen Aufzählung und CP-SAT, Längen aus den Koordinaten neu gerechnet, Rangtests gegen scipy, Netz-Tabellen gegen die erzeugten Instanzen).
* **Messung:** `test_frozen.py` (Schema, Größen, nie unter der Wahrheit, Neu-Rechnen eines Ausschnitts als Band von 0,5 Prozentpunkten, Live gleich Tabelle), `test_import.py`, `test_copies.py` (Kopien gleich den Quellen).
* **Aussagen:** `test_verdicts.py` (Schwellen 0,25 und 0,10, jede Zahl im Text an gesetzten Werten, Nullwächter), `test_claims.py` (jede Zahl dieser README), `test_presets.py` (erwartete Verdikt-Zeile je Preset), `test_edge_cases.py`, `test_experiments.py`.
* **Oberfläche:** `test_app.py` (jedes Preset, jeder Regler an seinen Grenzen, Reglermaximum der Live-Rechnung unter 60 Sekunden), `test_layout.py`, `test_footer.py`, `test_runtime_imports.py`, `test_modul_frisch.py`.

Ein Gradienten-Check entfällt: die Demo trainiert kein Netz. Linux-Check (`demo_linux_check.py`) steht aus; die Bänder sind so gesetzt, dass er bestehen sollte.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: Primäransicht und fünf Experimente |
| `ngg_constants.py` | Familien, Budgetstufen, Marken, Zwecke der Zufalls-Seeds, Raster, Regler, Presets |
| `ngg_count.py` | Zählregel: K, O, Prüfrunde M(n), Held-Karp-Übergänge, Zähler |
| `ngg_moves.py` | Zugmenge von 2-opt und Or-opt (M(n) verschiedene Züge), Deltas, Nachbarliste, Lokalminimum auf zweitem Weg |
| `ngg_construct.py` | Nächster Nachbar, Farthest Insertion, Zufallstour, Mehrfachstart |
| `ngg_search.py` | Abstieg, 2-opt mit Neustarts, Or-opt + ILS, Annealing; Budget vollständig gebucht |
| `ngg_tune.py` | Raster, Abstimmung, Wahlregel, tote Achsen und Spalten |
| `ngg_stats.py` | Lücke, Bootstrap, Klassen, Friedman, Wilcoxon (exakt), Bonferroni, Wilson |
| `ngg_costs.py` | Gegnerkurve (ln-linear), Break-even auf drei Wegen, Einstellkosten |
| `ngg_import.py` | Netz-Tabellen aus dem Export von Stück 3, Prüfung des `instanz_hash` |
| `ngg_experiments.py` | Experimente E0 bis E5: Tabellen lesen, Live-Rechnung mit Obergrenze, Vergleich in K und O, Gesamtkosten |
| `ngg_evaluation.py` | Verdikte als reine Funktionen, Zahlenformate |
| `ngg_befunde.py` | Befundtabelle dieser README |
| `ngg_presets.py`, `ngg_layout.py`, `ngg_visualization.py`, `ngg_texts.py` | Presets und Permalink, fester Kopf, Plotly-Figuren, Texte |
| `ngg_rng.py`, `ngg_rngblock.py`, `ngg_rngvec.py`, `ngg_scenario.py`, `ngg_exact.py`, `modul_frisch.py` | Kopien aus Stück 1 (Kopier-Test) und der Vorlage des Zufallsgenerators |
| `ngg_frozen.json`, `ngg_netz.json`, `ngg_ausblick50.json` | eingefrorene Messung der Gegner, Netz-Tabellen (Auszug des Exports), Ausblick 50 Orte |
| `tools/ngg_make_frozen.py`, `ngg_import_netz.py`, `ngg_kopieren.py`, `ngg_readme_befunde.py` | Messung in Stufen, Import des Exports, Kopien, Befundtabelle |
| `pytest.ini`, `ruff.toml`, `.github/workflows/tests.yml` | Marker `slow`, Lint-Einstellung, CI (Gerüst aus `new_demo.py`) |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (streamlit, numpy, plotly); dev: pytest, scipy, ortools (nur Gegenproben) |
| `tests/` | Kern, Orakel, Messung, Verdikte, Behauptungen, Presets, Layout, App |

## Bewusst nicht enthalten

Training des Netzes (Stücke 1, 2, 4), Einsatzverfahren und aktive Suche (Stück 3), Verteilungs- und Größenwechsel (Stück 5), Heatmap-Verfahren, Lin-Kernighan, LKH, EAX, Concorde, Nebenbedingungen, GPU-Laufzeit, Rechenzeit als Befund,
Abstimmung der Gegner je Familie, mehr als 50 Orte, 50 Orte live, Racing und Siegerfluch (siehe `einstellen-lohnt-demo`), Rangfolge-Kippen und Rangtest-Fehlalarme (siehe `vergleich-kippt-demo`), Gesamtkosten für andere Fahrzeuge
(siehe `meta-ebene-kosten-demo`), Nutzen im Betrieb.

## Lokal ausführen

```
pip install -r requirements.txt
streamlit run app.py
```

Gebaut mit Streamlit, Plotly und numpy.

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Neuronale kombinatorische Optimierung](https://sebastianhanisch.net/konzepte-neuronale-kombinatorische-optimierung.html).
