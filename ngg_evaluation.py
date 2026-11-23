"""Auswertung: Zahlenformate und alle Verdikte als reine Funktionen (die App ruft `getattr(st, art)(text)`).

Jedes Verdikt gibt `(art, text)` zurück; art: "success", "info" oder "warning". Alle Schwellen sind gesetzt (`ngg_constants`): ein Unterschied d = Lücke(Gegner) minus Lücke(Netz) in Prozentpunkten
zählt als „Netz schlägt“ bei d >= 0,25 und Intervall ohne 0, als „Gegner schlägt“ bei d <= -0,25 und Intervall ohne 0, als „gleich gut“ bei |d| < 0,10 oder Intervall mit 0, sonst als
„kleiner Unterschied“. **Jede Zahl im Text ist ein Argument der Funktion.** Leserichtung (Regel §10): „das Netz verliert“ steht, wenn es schon in K verliert; „das Netz gewinnt“ nur, wenn es auch in O
gewinnt; liegt die Entscheidung zwischen K und O, steht „die Antwort hängt an der Einheit“."""

import ngg_constants as C

MIN_INSTANZEN = C.MIN_INSTANZEN
NETZ_NAME = C.NETZ_NAMEN
GEGNER_NAME = {**C.GEGNER_NAMEN, **C.KONTROLL_NAMEN, "nn": "Nächster Nachbar", "fi": "Farthest Insertion"}


# ---------------------------------------------------------------------------------------------------------------- Zahlenformate (deutsch)
def de(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma (eine Zahl, die auf null rundet, ohne Minuszeichen)."""
    s = f"{x:.{stellen}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace(".", ",")


def de_vz(x: float, stellen: int = 2) -> str:
    """Zahl mit Dezimalkomma und Vorzeichen (eine Zahl, die auf null rundet, ohne Vorzeichen)."""
    s = f"{x:+.{stellen}f}"
    if float(s) == 0:
        s = s[1:]
    return s.replace(".", ",")


def zahl(n) -> str:
    """Ganzzahl mit Leerzeichen als Tausendertrenner (1 850)."""
    return f"{int(round(n)):,}".replace(",", " ")


def tsd(x: float) -> str:
    """Kandidatenbewertungen kurz: unter 10 000 ausgeschrieben, darüber in Tausend (292 Tsd.) oder Millionen (58,4 Mio.)."""
    if x < 10_000:
        return zahl(x)
    if x < 1_000_000:
        return f"{zahl(x / 1e3)} Tsd."
    return f"{de(x / 1e6, 1)} Mio."


def potenz(x: float) -> str:
    """Zahl in der Form 4,2·10^5 (für Break-even und Training)."""
    import math

    if x <= 0:
        return "0"
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    return f"{de(m, 1)}·10^{e}"


# ---------------------------------------------------------------------------------------------------------------- Klassen
def klasse(v: float, lo, hi) -> str:
    """Klasse von v = Gegner minus Netz (Prozentpunkte, positiv: Netz besser): netz, gegner, gleich, klein, zu_wenig (kein Intervall)."""
    if lo is None or hi is None:
        return "zu_wenig"
    ohne_null = lo > 0 or hi < 0
    if abs(v) < C.MARKE_GLEICH or not ohne_null:
        return "gleich"
    if abs(v) >= C.MARKE_KLAR:
        return "netz" if v > 0 else "gegner"
    return "klein"


KLASSEN_WORT = {"netz": "das Netz schlägt den Gegner", "gegner": "der Gegner schlägt das Netz", "gleich": "gleich gut (kein belegter Unterschied)",
                "klein": "kleiner Unterschied unter der Marke von 0,25 Prozentpunkten", "zu_wenig": "zu wenige Instanzen für ein Urteil"}


NETZ_GENITIV = {"zeiger": "Zeigernetzes", "merkmal": "Merkmalsnetzes"}


def touren(k: int) -> str:
    """„1 Tour“, „8 Touren“."""
    return "1 Tour" if k == 1 else f"{k} Touren"


def _zu_wenig(m: int) -> tuple:
    return "info", f"Zu wenige Instanzen für ein Urteil: {m} (mindestens {MIN_INSTANZEN} nötig)."


def _vor_hinter(v: float) -> str:
    return "vor" if v >= 0 else "hinter"


# ---------------------------------------------------------------------------------------------------------------- E1 Einstellung
def verdict_einstellung(gegner: str, m_t: int, r: int, e_f: float, k: int, m: int, a: float, b: float, lo, hi, identisch: bool = False) -> tuple:
    """Wirkung der Einstellung eines Gegners: a = mittlere Lücke in Standardeinstellung, b = eingestellt (Prozent), d = a - b mit Intervall [lo; hi]; m_t Abstimmungsinstanzen, r Einstellungen im Raster,
    e_f Kandidatenbewertungen der Abstimmung für dieses Budget, k Touren, m Testinstanzen."""
    name = GEGNER_NAME.get(gegner, gegner)
    if identisch:
        return "info", f"Die Abstimmung wählt den Standard; eingestellt und Standard sind bei {touren(k)} dasselbe Verfahren ({name})."
    if m < MIN_INSTANZEN:
        return _zu_wenig(m)
    d = a - b
    if lo is None or hi is None or abs(d) < C.MARKE_GLEICH or (lo <= 0 <= hi):
        wirkung, art = "ändert nichts nachweisbar an", "info"
    elif d >= C.MARKE_KLAR:
        wirkung, art = "senkt", "success"
    elif d <= -C.MARKE_KLAR:
        wirkung, art = "verschlechtert", "warning"
    else:
        wirkung, art = "ändert wenig an", "info"
    iv = "" if lo is None else f", Intervall [{de_vz(lo)}; {de_vz(hi)}]"
    return art, (f"Die Einstellung von {name} auf {m_t} Abstimmungsinstanzen ({r} Einstellungen, {tsd(e_f)} Kandidatenbewertungen) {wirkung} die mittlere Lücke bei {touren(k)} "
                 f"auf den {m} Testinstanzen von {de(a)} auf {de(b)} % ({de_vz(d)} Punkte{iv}).")


# ---------------------------------------------------------------------------------------------------------------- E2 Budget
def verdict_budget(netz: str, familie: str, k: int, K: float, ops: float, gegner: str, v_K: float, lo, hi, kl_K: str, v_O: float, kl_O: str, z_K: int, z_O: int,
                   m: int, familien: int = 3, obergrenze: bool = False, eingestellt: bool = True, kontrolle: tuple | None = None) -> tuple:
    """Drei Sätze: (1) der Vergleich in K, (2) die Einheit und der Vergleich in O, (3) die Zählung über die Familien und die Leserichtung; `kontrolle` = (Name, v, Klasse) der besseren Kontrolle (Nächster Nachbar
    oder Farthest Insertion mit k Starts). v = Gegner minus Netz (positiv: Netz vorn)."""
    if m < MIN_INSTANZEN:
        return _zu_wenig(m)
    nn = NETZ_NAME[netz]
    gn = GEGNER_NAME.get(gegner, gegner)
    art_gegner = "besten eingestellten" if eingestellt else "besten"
    iv = "" if lo is None else f" [{de_vz(lo)}; {de_vz(hi)}]"
    s1 = (f"Bei {touren(k)} (K = {zahl(K)}, O = {zahl(ops)}) liegt das {nn} auf {C.ANZEIGE_FAMILIE[familie]} {de(abs(v_K))} Punkte {_vor_hinter(v_K)} dem {art_gegner} Gegner ({gn}){iv}: "
          f"{KLASSEN_WORT[kl_K]}.")
    zusatz = " (Der Gegner bekommt höchstens 24 320 Kandidatenbewertungen; das Netz braucht mehr als er: der Befund gilt erst recht.)" if obergrenze else ""
    s2 = (f"Gleiche Zahl Kandidatenbewertungen ist die Einheit, die das Netz begünstigt (eine Merkmalszeile oder ein Zeigerwert kostet mehr als ein Delta); in groben Operationen liegt der Gegner "
          f"{de(abs(v_O))} Punkte {'hinter' if v_O >= 0 else 'vor'} dem Netz: {KLASSEN_WORT[kl_O]}.{zusatz}")
    s3 = f"Das Netz schlägt den Gegner in {z_K} von {familien} Familien (K) und in {z_O} von {familien} (O)."
    if kontrolle is not None:
        kn, kv, kk = kontrolle
        s3 += f" Die Kontrolle {kn} liegt {de(abs(kv))} Punkte {_vor_hinter(kv)} dem Netz (K): {KLASSEN_WORT[kk]}."
    if kl_K in ("gegner", "klein") and v_K < 0:
        lese = "Das Netz verliert schon in K."
        art = "warning"
    elif kl_K == "netz" and kl_O == "netz":
        lese = "Das Netz gewinnt, auch in O."
        art = "success"
    elif kl_K == "netz":
        lese = "Die Antwort hängt an der Einheit: in K gewinnt das Netz, in O nicht."
        art = "info"
    else:
        lese = "In K ist kein Unterschied belegt; die Antwort hängt an der Einheit und an den Instanzen."
        art = "info"
    return art, " ".join([s1, s2, s3, lese])


# ---------------------------------------------------------------------------------------------------------------- E3 Kontrolle
def _satz_gegen(kl: str, name: str) -> str:
    return {"netz": f"schlägt {name}", "gegner": f"verliert gegen {name}", "gleich": f"ist von {name} nicht unterscheidbar",
            "klein": f"liegt nur um einen kleinen Unterschied (unter 0,25 Punkten) neben {name}", "zu_wenig": f"hat gegen {name} zu wenige Instanzen"}[kl]


def verdict_kontrolle(K: int, a_fi: float, b_nn: float, c_netz: float, netz: str, m: int, s: int, kl_nn: str, kl_fi: str, z: float, z2: float,
                      mehr: dict | None = None) -> tuple:
    """Eine Konstruktion je Instanz: Farthest Insertion a_fi, Nächster Nachbar b_nn, Netz c_netz (Prozent, Mittel über m Instanzen und s Gewichts-Seeds), Klassen des Netzes gegen beide,
    Zufallstour z und nach Verbesserung z2. `mehr` (mit Verbesserung): {"K": Gesamtzahl, "netz": Lücke, "nn_n": Lücke, "fi_n": Lücke, "kl_nn": Klasse, "kl_fi": Klasse}."""
    if m < MIN_INSTANZEN:
        return _zu_wenig(m)
    nn = NETZ_NAME[netz]
    text = (f"Mit {zahl(K)} Kandidatenbewertungen je Instanz erreicht Farthest Insertion {de(a_fi)} %, der Nächste Nachbar {de(b_nn)} %, das {nn} {de(c_netz)} % "
            f"(Mittel über {m} Instanzen und {s} Gewichts-Seeds); das Netz {_satz_gegen(kl_nn, 'den Nächsten Nachbarn')} und {_satz_gegen(kl_fi, 'Farthest Insertion')}. "
            f"Eine Zufallstour liegt im Mittel {de(z)} % über dem Optimum; nach Verbesserung bis zum Lokalminimum sind es {de(z2)} %.")
    if mehr is not None:
        text += (f" Mit n Touren ({zahl(mehr['K'])} Kandidatenbewertungen) erreicht das Netz {de(mehr['netz'])} %, der Nächste Nachbar mit n Starts {de(mehr['nn_n'])} % und Farthest "
                 f"Insertion mit n Starts {de(mehr['fi_n'])} %: das Netz {_satz_gegen(mehr['kl_nn'], 'den Nächsten Nachbarn mit n Starts')} und {_satz_gegen(mehr['kl_fi'], 'Farthest Insertion mit n Starts')}; "
                 f"die Verbesserung kostet alle gleich viel.")
    art = "warning" if kl_fi == "gegner" else ("success" if kl_fi == "netz" else "info")
    return art, text


# ---------------------------------------------------------------------------------------------------------------- E4 Gesamtkosten
def verdict_gesamtkosten(netz: str, E: float, gegner: str, q: float, m: int, c_n: float, c_g, e_g: float, nstar_K, o_n: float, o_g, nstar_O, status: str = "ok",
                         q_min: float | None = None, E_O: float | None = None) -> tuple:
    """Training des Netzes (E Kandidatenbewertungen, Vorwärtsanteil) gegen die Zahl gelöster Instanzen: N* in K und in O, bei gleicher mittlerer Lücke q (Prozent). c_n, c_g: Einsatz je Instanz in K;
    o_n, o_g in O; e_g Einstellkosten des Gegners (K); status des Gegners: ok, schon_am_anfang, nicht_erreicht (dann ohne c_g und N*)."""
    nn = NETZ_NAME[netz]
    gn = GEGNER_NAME.get(gegner, gegner)
    vor = (f"Voraussetzungen: n = 20 gleichverteilt, Lücke als Mittel über {m} Instanzen, Gegnerkurve zwischen den Stützstellen ln-linear interpoliert, Training nur Vorwärtsanteil in K "
           f"und das Dreifache der Vorwärtskosten in O (Annahme).")
    if status == "nicht_erreicht":
        mn = f" (kleinste gemessene Lücke {de(q_min)} %)" if q_min is not None else ""
        return "info", (f"Der Gegner {gn} erreicht die Lücke {de(q)} % des {nn} in den gemessenen Budgets (bis 24 320 Kandidatenbewertungen) nicht{mn}: es gibt keinen Break-even aus der Messung, "
                        f"und es wird nicht darüber hinaus fortgesetzt. {vor}")
    eg = f", Einstellkosten des Gegners {tsd(e_g)} K" if e_g else ""
    teil_k = (f"erst nach N* = {zahl(nstar_K)} gelösten Instanzen" if nstar_K is not None else "nie")
    teil_o = (f"erst nach N* = {zahl(nstar_O)}" if nstar_O is not None else "nie")
    text = (f"In K zahlt sich das Training des {NETZ_GENITIV[netz]} ({tsd(E)} Kandidatenbewertungen) gegen {gn} bei gleicher Lücke ({de(q)} %) {teil_k} aus "
            f"(Einsatz je Instanz {zahl(c_n)} gegen {zahl(c_g)} K{eg}); in O {teil_o} (Einsatz {zahl(o_n)} gegen {zahl(o_g)} O).")
    if nstar_K is None:
        text += f" Der Gegner erreicht {de(q)} % mit höchstens so vielen Kandidatenbewertungen wie das Netz bei gleicher Lücke."
        if status == "schon_am_anfang" and c_n <= 190 and any(s in gn for s in ("Farthest Insertion", "(eingestellt)", "eingestellt")):
            text += (" Das gilt in der gezählten Einheit: Farthest Insertion zählt 190 Kandidatenbewertungen je Tour, bewertet real aber etwa 360 (und der bei 1 Tour eingestellte Gegner ist eine Farthest-Insertion-Tour); "
                     "mit dem realen Aufwand läge N* bei rund einer Million Touren.")
    text += " " + vor
    if nstar_K is None:
        art = "warning"
    elif nstar_K <= C.N_STERN_SOFORT:
        art = "success"
    else:
        art = "info"
    return art, text


# ---------------------------------------------------------------------------------------------------------------- E5 Ausblick
def verdict_ausblick(e_inst: int, a: float, b: float, c: float, d: float, K_nn_ls: int, bewiesen: int, gesamt: int = 200) -> tuple:
    """Zahlen der Tabelle (n = 50, eingefroren): Zeigernetz a, Nächster Nachbar b, Farthest Insertion c, Nächster Nachbar + 2-opt + Or-opt d; K_nn_ls Kandidatenbewertungen; bewiesen von gesamt Instanzen."""
    x, y = b - a, a - c
    return "info", (f"Bei n = 50 liegt das Zeigernetz (4 000 Schritte, 5 Gewichts-Seeds, {de(a)} %) bei 1 225 Kandidatenbewertungen {de(x)} Punkte unter dem Nächsten Nachbarn ({de(b)} %) und "
                    f"{de(y)} Punkte über Farthest Insertion ({de(c)} %); Nächster Nachbar + 2-opt + Or-opt erreicht {de(d)} % mit {zahl(K_nn_ls)} Kandidatenbewertungen. "
                    f"Ein exakter Löser beweist {bewiesen} von {gesamt} Instanzen als optimal.")


# ---------------------------------------------------------------------------------------------------------------- Rangtest
def rangtest_zeile(m: int, k: int, friedman_p: float, wilcoxon: list, alpha_bonf: float) -> str:
    """Eine Zeile zum Rangtest: Friedman über k Verfahren und m Blöcke, Wilcoxon je Gegner mit dem Niveau alpha_bonf. `wilcoxon`: [(Name, p, p_min)]. Unter 6 Blöcken ist kein p unter 0,05 erreichbar."""
    if m < C.MIN_RANGTEST:
        pmin = 2.0 / 2 ** m if m > 0 else 1.0
        return f"Rangtest nicht aussagekräftig: bei {m} Blöcken ist der kleinste erreichbare p-Wert {de(pmin, 4)} (2/2^{m})."
    teile = [f"{n}: p = {de(p, 4)}" + (" (unter dem Niveau)" if p < alpha_bonf else "") for n, p, _ in wilcoxon]
    return (f"Friedman über {k} Verfahren und {m} Instanzen: p = {de(friedman_p, 4)}. Wilcoxon (gepaart, exakt) Netz gegen je einen Gegner, Niveau nach Bonferroni {de(alpha_bonf, 4)} (je Zelle, nicht über alle Zellen): " + "; ".join(teile) + ".")
