"""Konstanten: Familien, Budgetstufen, Marken, Zwecke der Zufalls-Seeds, Regler-Grenzen und Presets.

Die Namen `FAMILIEN` bis `GITTER_RAUSCHEN` und `ZWECK_INSTANZ` führt die Kopie `ngg_scenario.py` (aus Stück 1) unverändert; `tests/test_copies.py` vergleicht sie mit der Quelle."""

# --- Instanzen (Namen und Werte der Quelle zeigernetz-demo / hyperheuristik-demo) -------------------------------------------------------------
FAMILIEN = ("gleich", "cluster", "gitter")  # Index = Schlüssel der Zufalls-Seeds
FAMILIE_HAND = "hand"
SEITE = 1000.0
CLUSTER_ZAHL, CLUSTER_SIGMA = 5, 40.0
GITTER_FAKTOR, GITTER_RAUSCHEN = 1.5, 0.1
ZWECK_INSTANZ = 11                      # Wert der Quelle hhw_scenario

HAND_PUNKTE = ((0, 0), (6, 0), (6, 8), (0, 8), (3, 4))   # Handbeispiel: Rechteck 6 x 8 mit Mittelpunkt, alle Abstände ganzzahlig
N_HAND = 5
N = 20                                  # Orte aller eingefrorenen Messungen
N_TEST = 30                             # Testinstanzen je Familie (Zufalls-Seed 0 bis 29)
N_TUNE = 20                             # Abstimmungsinstanzen `gleich` (Zufalls-Seed ab VAL_OFFSET, nie die Testinstanzen)
VAL_OFFSET = 1000
TUNE_LAEUFE = 3                         # Läufe je Einstellung und Abstimmungsinstanz
GEGNER_SEEDS = 10                       # Zufalls-Seeds der Gegner je Testinstanz in der eingefrorenen Messung
NETZ_SEEDS = 5                          # Gewichts-Zufalls-Seeds der Netze (Export)

# --- Budget (Kandidatenbewertungen K, grobe Operationen O) -----------------------------------------------------------------------------------
K_STUFEN = (1, 2, 3, 4, 6, 8, 32, 128)  # Touren; Budget K = k * n (n - 1) / 2
OPS_JE_KANDIDAT = 8                     # Annahme (Q5): grobe Operationen je Kandidatenbewertung der klassischen Verfahren
LIVE_GRENZE = 1_000_000                 # höchstens so viele Kandidatenbewertungen je Klick (Regel der Linie)
LIVE_PRESET_GRENZE = 510_000                   # Plan: höchstens 0,5 Mio.; die Primäransicht rechnet 6 Varianten x 3 Zufalls-Seeds = 501 600 Kandidatenbewertungen
LISTE = 8                               # Nachbarliste: die 8 nächsten Nachbarn
KICK_FENSTER = 10                       # lokale Doppelbrücke: Fenster in Positionen
SCHWELLE_ILS = 0.01                     # zweite Annahmeregel der ILS: bis 1 % über der besten Länge

# --- Auswertung ------------------------------------------------------------------------------------------------------------------------------
MARKE_KLAR, MARKE_GLEICH = 0.25, 0.10   # Prozentpunkte (wie M2 und Stück 1)
MARKE_ABSTIMMUNG = 0.10                 # Unterschied unter dieser Marke: Standard bleibt
BOOTSTRAP_ZIEHUNGEN = 2000
ALPHA = 0.05
MIN_INSTANZEN = 3                       # weniger Instanzen: „zu wenige Instanzen für ein Urteil“
MIN_RANGTEST = 6                        # unter 6 Blöcken ist kein p-Wert unter 0,05 erreichbar (2 / 2^m)
N_STERN_SOFORT, N_STERN_VIELE = 10 ** 3, 10 ** 6

# --- Zwecke der Zufalls-Seeds (Bereich ngg 250 bis 299, Q3) ---------------------------------------------------------------------------------
ZWECK_GEGNER = 250                      # Lauf eines Gegners je (Familie, Instanz, Zufalls-Seed, Variante)
ZWECK_ABSTIMMEN = 251                   # Lauf der Abstimmung je (Gegner, Einstellung, Instanz, Lauf)
ZWECK_BOOT = 252                        # Bootstrap-Ziehungen
ZWECK_KONTROLLE = 253                   # Zufallstouren und Startstädte der Kontrollgegner
ZWECK_LIVE = 254                        # Live-Läufe der App

# --- Gegner ----------------------------------------------------------------------------------------------------------------------------------
GEGNER = ("neustart", "ils", "anneal")
GEGNER_NAMEN = {"neustart": "2-opt mit Neustarts", "ils": "Or-opt + ILS", "anneal": "Simulated Annealing"}
KONTROLLEN = ("nn_mehrfach", "fi_mehrfach")
KONTROLL_NAMEN = {"nn_mehrfach": "Nächster Nachbar mit k Starts", "fi_mehrfach": "Farthest Insertion mit k Starts"}
VARIANTEN = ("neustart_std", "neustart_tuned", "ils_std", "ils_tuned", "anneal_std", "anneal_tuned", "nn_mehrfach", "fi_mehrfach")
STANDARD = {
    "neustart": {"start": "zufall", "nachbarschaft": "2opt", "liste": 0},
    "ils": {"kick": "global", "annahme": "besser", "liste": 0, "start": "nn"},
    "anneal": {"t0": 0.8, "tend": 0.01, "oropt": 0.5, "start": "nn"},
}
GESTRICHEN = {"ils": {"annahme": ("besser", "schwelle")}}   # Rasterachsen, die auf den Abstimmungsinstanzen nie etwas änderten (Nullspaltenregel): Standard bleibt, siehe README
RASTER = {
    "neustart": {"start": ("zufall", "nn", "fi"), "nachbarschaft": ("2opt", "2opt+oropt"), "liste": (0, LISTE)},
    "ils": {"kick": ("global", "lokal"), "liste": (0, LISTE), "start": ("nn", "fi")},       # Achse „Annahme“ im Bau gestrichen (toter Zweig, siehe GESTRICHEN)
    "anneal": {"t0": (0.05, 0.2, 0.8), "tend": (0.002, 0.01), "oropt": (0.0, 0.5), "start": ("nn", "fi")},
}
NETZE = ("zeiger", "merkmal", "beide")
NETZ_NAMEN = {"zeiger": "Zeigernetz", "merkmal": "Merkmalsnetz"}
EXPORT_NETZ = {"zeigernetz": "zeiger", "merkmalsnetz": "merkmal"}
MODI = ("greedy", "sampling", "mehrfach")
MODUS_NAMEN = {"greedy": "Greedy (eine Tour)", "sampling": "Sampling (k Touren)", "mehrfach": "Mehrfachstart (20 Touren)"}
EINSTELLUNGEN = ("standard", "tuned", "beide")
EINSTELLUNG_NAMEN = {"standard": "Standard", "tuned": "eingestellt", "beide": "beide"}
FAMILIEN_AUSWAHL = FAMILIEN + (FAMILIE_HAND,)
ANZEIGE_FAMILIE = {"gleich": "gleichverteilt", "cluster": "Cluster", "gitter": "Gitter", "hand": "Handbeispiel (5 Orte)"}

# --- Regler ----------------------------------------------------------------------------------------------------------------------------------
SEED_MAX = N_TEST - 1
LIVE_INST_MIN, LIVE_INST_MAX, DEFAULT_LIVE_INST = 3, 12, 6
LIVE_SEEDS_MIN, LIVE_SEEDS_MAX, DEFAULT_LIVE_SEEDS = 1, 5, 3
KONTROLL_INST_MIN, KONTROLL_INST_MAX, DEFAULT_KONTROLL_INST = 3, 30, 10
N_STUFEN = (1, 10, 100, 1000, 10_000, 100_000, 1_000_000, 10_000_000)
DEFAULT_N_INSTANZEN = 1000
AUSWAHL_JA_NEIN = ("ein", "aus")
SPALTEN = ("K und O", "K", "O")

FARBEN = {
    "netz": "#d62728", "zeiger": "#d62728", "merkmal": "#9467bd", "neustart": "#1f77b4", "ils": "#2ca02c", "anneal": "#ff7f0e", "nn_mehrfach": "#7f7f7f", "fi_mehrfach": "#8c564b",
    "wahrheit": "#111111",
}

PRESETS = {
    "Eine Konstruktion (k = 1)": {"familie": "gleich", "seed": 0, "netz": "merkmal", "k": 1, "einstellung": "beide", "modus": "greedy", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K und O"},
    "Handbeispiel: fünf Orte": {"familie": "hand", "seed": 0, "netz": "merkmal", "k": 1, "einstellung": "beide", "modus": "greedy", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K und O"},
    "Zwei Touren auf dem Gitter": {"familie": "gitter", "seed": 0, "netz": "merkmal", "k": 2, "einstellung": "beide", "modus": "sampling", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K und O"},
    "Acht Touren": {"familie": "gleich", "seed": 0, "netz": "merkmal", "k": 8, "einstellung": "beide", "modus": "sampling", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K und O"},
    "Viele Touren (k = 128)": {"familie": "gleich", "seed": 0, "netz": "merkmal", "k": 128, "einstellung": "beide", "modus": "sampling", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K und O"},
    "Cluster: früher Kipppunkt": {"familie": "cluster", "seed": 0, "netz": "merkmal", "k": 3, "einstellung": "beide", "modus": "sampling", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K und O"},
    "Gesamtkosten des Trainings": {"familie": "gleich", "seed": 0, "netz": "merkmal", "k": 1, "einstellung": "beide", "modus": "greedy", "gegner4": "neustart_tuned", "N": 100_000, "spalten": "K und O"},
    "Ausblick n = 50": {"familie": "gleich", "seed": 0, "netz": "zeiger", "k": 1, "einstellung": "beide", "modus": "greedy", "gegner4": "neustart_tuned", "N": 1000, "spalten": "K"},
}
PRESET_HELP = {
    "Eine Konstruktion (k = 1)": "Das Merkmalsnetz baut eine Tour (190 Kandidatenbewertungen); die Gegner bekommen dasselbe Budget: vor den Standard-Gegnern, hinter den eingestellten und hinter Farthest Insertion.",
    "Handbeispiel: fünf Orte": "Fünf Orte, von Hand nachrechenbar: Nächster Nachbar 32, Farthest Insertion und das Optimum 30, eine Prüfrunde 50 Züge.",
    "Zwei Touren auf dem Gitter": "Auf Gitter-Instanzen (für das Netz eine fremde Familie) liegt das Netz bei zwei Touren gleichauf mit den Standard-Gegnern und hinter den eingestellten.",
    "Acht Touren": "Achtmal das Budget einer Konstruktion: der eingestellte Gegner liegt weit vorn (0,07 gegen 6,12 % beim Merkmalsnetz auf gleichverteilten Instanzen), auch der beste Standard-Gegner liegt vor dem Netz.",
    "Viele Touren (k = 128)": "128 Touren (24 320 Kandidatenbewertungen): die Gegner liegen nahe am Optimum, das Netz bleibt zurück.",
    "Cluster: früher Kipppunkt": "Auf Cluster-Instanzen (für das Netz fremd) kippt der Vergleich schon bei wenigen Touren.",
    "Gesamtkosten des Trainings": "Training und Einsatz gegen die Zahl der gelösten Instanzen: ab wie vielen Instanzen zahlt sich das Training aus (100 000 Instanzen eingestellt)?",
    "Ausblick n = 50": "Nur eine eingefrorene Tabelle aus der Vormessung (50 Orte, Zeigernetz), keine Live-Rechnung.",
}
