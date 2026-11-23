"""Texte der App (Z1 des Plans): Titel, Einleitung, Kernfragen, Erklärtexte, Tabelle „So rechnet die Demo“, Grenzen, Formeln. Keine Zahl ohne Voraussetzung; das Wort „TLA“ kommt nirgends vor."""

TITEL = "🥊 Das Netz gegen eingestellte Gegner: was kostet das Training?"

EINLEITUNG = """
Diese Demo stellt ein kleines **Netz**, das Rundtouren baut, gegen **eingestellte Gegner**: 2-opt mit Neustarts, Or-opt mit Iterated Local Search und Simulated Annealing, dazu als Kontrolle
Nächster Nachbar, Farthest Insertion und die Zufallstour, und gegen den **exakten Löser** als Wahrheit. Gezählt wird in **Kandidatenbewertungen (K)** und **groben Operationen (O)** nebeneinander;
das **Training** steht als dritter Posten daneben und wird gegen die Zahl der gelösten Instanzen gerechnet (`🔬 Gesamtkosten`). Alle Instanzen sind erfunden (20 Orte), alle Gegner eigene Umsetzungen, die
Netze kommen als vorgerechnete Tabelle (Zeigernetz aus `zeigernetz-demo`, Merkmalsnetz aus `zugwahl-lernen-demo`, gerechnet in `rechnen-beim-einsatz-demo`). Wer zuerst ohne Fachbegriffe lesen will, öffnet **💬 In einfachen Worten**.
"""

KERNFRAGEN = [
    ("Sind die Gegner wirklich eingestellt, oder sind sie ein Strohmann?", "🔬 Einstellung"),
    ("Wo schlägt das Netz sie, wenn man gleich viel zählt, und in welcher Einheit?", "🔬 Budget"),
    ("Was schlägt das Netz schon bei einer einzigen Konstruktion nicht?", "🔬 Kontrollgegner"),
    ("Wie viele Instanzen muss man lösen, bis sich das Training auszahlt?", "🔬 Gesamtkosten"),
    ("Was sagt der Ausblick bei 50 Orten?", "🔬 Ausblick"),
]

SO_RECHNET_KOPF = ["Verfahren", "Rolle", "Was ein Kandidat ist", "K je Konstruktion", "O je Kandidat", "eingestellt?"]
SO_RECHNET = [
    ["2-opt mit Neustarts", "Gegner", "ein bewerteter Zug der Zugliste (ein Delta)", "Zufallstour 1; Nächster Nachbar oder Farthest Insertion 190", "8", "ja (Raster 12)"],
    ["Or-opt + ILS (Iterated Local Search)", "Gegner", "ein bewerteter Zug; ein Kick kostet 1", "Start 190", "8", "ja (Raster 8)"],
    ["Simulated Annealing", "Gegner", "ein zufällig gezogener, bewerteter Zug", "Start 190", "8", "ja (Raster 24)"],
    ["Nächster Nachbar (mit k Starts)", "Kontrolle", "ein Abstand zu einem unbesuchten Ort", "190", "8", "nein"],
    ["Farthest Insertion (mit k Starts)", "Kontrolle", "wie beim Nächsten Nachbarn gezählt (real etwa doppelt so viele Bewertungen)", "190", "8", "nein"],
    ["Zufallstour", "Kontrolle", "die ganze Tour", "1", "8", "nein"],
    ["Exakter Löser (Held-Karp)", "Wahrheit", "ein Übergang der Teilmengenrechnung", "44 826 662 Übergänge je Instanz (etwa 235 930 Konstruktionen)", "nicht gezählt", "nein"],
    ["Zeigernetz (Pointer Network)", "Netz", "ein Zeigerwert", "190", "246 384 je Tour", "Tabelle (nicht neu trainiert)"],
    ["Merkmalsnetz", "Netz", "eine Merkmalszeile", "190", "47 642 je Tour", "Tabelle (nicht neu trainiert)"],
]
SO_RECHNET_NOTE = (
    "**Zwei Zählweisen für das Netz.** K begünstigt das Netz: eine Merkmalszeile oder ein Zeigerwert kostet viel mehr als ein Delta, zählt aber wie eines. O benachteiligt es: Matrixprodukte gegen acht Operationen je Delta. "
    "Welche Einheit gilt, ist eine Annahme, keine Messung. Das **Training** steht als dritter Posten daneben, **getrennt** von K und O des Einzelvergleichs. Zeit ist nie ein Befund."
)

GRENZEN = """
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
"""

FORMELN = [
    ("Kandidatenbewertungen und Budget (n Orte, k Touren):", r"K_{\text{Konstruktion}} = \frac{n(n-1)}{2},\qquad B = k\cdot\frac{n(n-1)}{2}"),
    ("Zahl der Zugkandidaten von 2-opt und Or-opt (Segmentlänge 1 bis 3, Einfügekanten außerhalb, Länge ≥ 2 in beiden Richtungen):",
     r"M(n) = \frac{n(n-3)}{2} + n\bigl[(n-2) + 2(n-3) + 2(n-4)\bigr] = \frac{n(11n-35)}{2}"),
    ("Exakter Löser (Held-Karp, Übergänge bei festem Start):", r"U(n) = (n-1)(n-2)\,2^{\,n-3} + 2(n-1)"),
    ("Lücke und gepaarter Unterschied je Instanz $i$ (positiv: Netz besser):", r"g_i(V) = 100\,\frac{L_i(V) - L_i^{\ast}}{L_i^{\ast}},\qquad \Delta_i = g_i(\text{Gegner}) - g_i(\text{Netz})"),
    ("Klasse mit den Marken $0{,}25$ und $0{,}10$ Prozentpunkte: „Netz schlägt“ bei $\\bar\\Delta \\ge 0{,}25$ und Intervall ohne $0$, „Gegner schlägt“ bei $\\bar\\Delta \\le -0{,}25$ und Intervall ohne $0$, "
     "„gleich gut“ bei $|\\bar\\Delta| < 0{,}10$ oder Intervall mit $0$, sonst „kleiner Unterschied“.", None),
    ("Annealing (Metropolis-Annahme, geometrische Abkühlung über das Budget $B$):", r"P(\text{annehmen}) = \min\bigl(1,\ e^{-\delta/T}\bigr),\qquad T_t = T_0\Bigl(\frac{T_{\text{end}}}{T_0}\Bigr)^{t/B}"),
    ("Rangtest (Friedman über $k$ Verfahren und $b$ Instanzen, Rangsummen $R_j$, Gleichstandskorrektur $C$) und Bonferroni-Niveau bei $m$ Vergleichen:",
     r"Q = \frac{1}{C}\Bigl[\frac{12}{b\,k\,(k+1)}\sum_{j=1}^{k} R_j^{2} - 3\,b\,(k+1)\Bigr],\qquad \alpha_{\text{Bonf}} = \frac{\alpha}{m}"),
    ("Wilson-Intervall für einen Anteil $\\hat p = x/n$ (95 %, $z = 1{,}96$):", r"\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}"),
    ("Gegnerkurve (ln-linear zwischen den Stützstellen $(\\beta_a, q_a)$ und $(\\beta_b, q_b)$) und das Budget, das der Gegner für die Lücke $q$ braucht:",
     r"q(\beta) = q_a + \frac{\ln\beta - \ln\beta_a}{\ln\beta_b - \ln\beta_a}\,(q_b - q_a),\qquad c_G(q) = q^{-1}(q)"),
    ("Gesamtkosten und Break-even (Training $E_N$, Einstellen $e_G$, Einsatz je Instanz $c_N$ und $c_G(q)$ bei gleicher mittlerer Lücke $q$):",
     r"C_N(N) = E_N + N\,c_N,\qquad C_G(N) = e_G + N\,c_G(q),\qquad N^{\ast} = \Bigl\lceil \frac{E_N - e_G}{c_G(q) - c_N} \Bigr\rceil \text{ (nie, wenn } c_G(q) \le c_N)"),
    ("Grobe Operationen: Zeigernetz ($d = 32$ die Einbettungsbreite; mit $n = 20$ ergibt das $211\\,200 + 35\\,184 = 246\\,384$), Kodierer und Dekodierer einer Tour:", r"O_{\text{Kod}} = 2nd + 8nd^2 + 2n^2d + nd^2,\qquad O_{\text{Dek}} = 2d^2 + (n-1)(d^2 + nd + 4n)"),
    ("Merkmalsnetz, Nächster Nachbar, Farthest Insertion und ein Delta (Zeilen mit je 144 Operationen, Konvention der Linie: 8 je Kandidat):",
     r"O_{\text{Merkmal}} = (n-1)\bigl(2n^2 + n(8 + \log_2 n)\bigr) + \frac{n(n-1)}{2}\cdot 144 + n^2,\qquad O_{\text{klassisch}} = 8\,K"),
]
FORMEL_SYMBOLE = (
    "**Weitere Symbole** (die übrigen stehen in der Lesehilfe oben): $M$ Zugkandidaten je Prüfrunde; $U$ Übergänge des exakten Lösers; "
    "$T_0$, $T_{\\text{end}}$ Anfangs- und Endtemperatur; $\\delta$ Längenänderung eines Zugs; $R_j$ Rangsumme; $Q$ Friedman-Statistik; $m$ Zahl der Vergleiche."
)

QUELLEN = (
    "**Literatur** (nur, was gelesen und geprüft ist): Liu u. a. 2022 (Netze fallen unter gleichen Bedingungen hinter klassische Löser, auch bei kleinen gleichverteilten Instanzen; die Gegner laufen dort überwiegend mit Standardparametern, und das Einstellen senkt ihre Lücke deutlich), Accorsi, Lodi und Vigo (Leitlinien für "
    "Vergleiche: beste verfügbare Gegner, gepaarter Wilcoxon-Test mit Bonferroni-Korrektur, Konvergenzprofile), Kool u. a. 2019 (Farthest Insertion mit 2,36 % bei 20 Orten als Vergleichswert). "
    "Die Belegstufen stehen in der README."
)

WEITERLESEN = (
    "**Weiterlesen:** `vergleich-kippt-demo` ([live](https://sebastianhanisch-vergleich-kippt-demo.streamlit.app/): die Rangfolge kippt mit Maß, Einstellung, Budget und Familie), "
    "`einstellen-lohnt-demo` ([live](https://sebastianhanisch-einstellen-lohnt-demo.streamlit.app/): Gitter, Zufallssuche, Racing, Siegerfluch), "
    "`suche-verfahrenswahl-demo` ([live](https://sebastianhanisch-suche-verfahrenswahl-demo.streamlit.app/): Entscheidungskarte mit Zählweise) und `meta-ebene-kosten-demo` (Gesamtkosten der Meta-Ebene)."
)

# Annahmenblock: gleich dem Abschnitt „Ehrliche Grenzen“ der README (Test)
ASSUMPTIONS_MARKDOWN = GRENZEN.strip()
