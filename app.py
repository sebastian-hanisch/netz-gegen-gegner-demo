"""Das Netz gegen eingestellte Gegner: was kostet das Training? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 6 der Linie „Neuronale kombinatorische Optimierung erklärt“. Kein Training in der App: die Netze liegen als eingefrorene Tabelle vor; live rechnen nur die Gegner (höchstens
1 000 000 Kandidatenbewertungen je Klick) und der exakte Löser (eine Instanz, 20 Orte).

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import ngg_constants as C
import ngg_construct as CO
import ngg_costs as K
import ngg_evaluation as E
import ngg_exact as EX
import ngg_experiments as X
import ngg_import as IM
import ngg_presets as P
import ngg_stats as ST
import ngg_texts as TX
import ngg_tune as T
import ngg_visualization as V
from ngg_count import (
    budget_K,
    held_karp_uebergaenge,
    kandidaten_M,
    konstruktion_K,
    konstruktionen_je_held_karp,
)
from ngg_layout import dunkles_design, kopf_css

st.set_page_config(page_title="Das Netz gegen eingestellte Gegner – Sebastian Hanisch", layout="wide")
modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Zwischengespeicherte Rechnungen
# ---------------------------------------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _frozen():
    return X.lade_frozen()


@st.cache_data(show_spinner=False)
def _netz():
    return IM.lade_netz()


@st.cache_data(show_spinner=False)
def _hand():
    return X.hand_zahlen()


@st.cache_data(show_spinner=False)
def _live_verlauf(fam, i, seeds):
    return X.live_verlauf(fam, i, seeds, _frozen())


@st.cache_data(show_spinner=False)
def _held_karp(fam, i):
    ctx, _, _ = X.instanz(fam, i)
    return EX.held_karp_tour(ctx.D)


@st.cache_data(show_spinner=False)
def _live_gegner(fam, inst, seeds, gegner, k, tuned):
    return X.live_gegner(fam, inst, seeds, gegner, k, tuned, _frozen())


@st.cache_data(show_spinner=False)
def _live_kontrolle(fam, m):
    return X.live_kontrolle(fam, m, _frozen())


def md_tabelle(kopf, zeilen, fett_zeilen=()):
    """Markdown-Tabelle; `fett_zeilen`: Indizes der hervorgehobenen Zeilen."""
    out = ["| " + " | ".join(kopf) + " |", "|" + "|".join("---" for _ in kopf) + "|"]
    for i, z in enumerate(zeilen):
        zz = [f"**{c}**" if (i in fett_zeilen and str(c)) else str(c) for c in z]
        out.append("| " + " | ".join(zz) + " |")
    return "\n".join(out)


def pct(x, s=2):
    return E.de(x, s) + " %"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Kopf, Einleitung
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title(TX.TITEL)
st.markdown(TX.EINLEITUNG)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/training-lohnt-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich eine Werkstatt vor, die jeden Tag Bretter zuschneidet. Ein Handwerker hat sein Werkzeug an anderen Brettern gut eingestellt. Nun gibt es eine Maschine, die je Brett nur einen Knopfdruck braucht, aber erst gekauft und eingerichtet werden muss.

Die Demo spielt das mit einem Netz nach, das Rundtouren baut, und mit klassischen Verfahren als Handwerkern. Sie zählt auf zwei Arten, in Vergleichen und in groben Rechenschritten, und stellt das **Training** des Netzes als eigenen Posten daneben: Wie viele Touren müsste man planen, bis sich das Anlernen auszahlt?

Ob das Netz vorn liegt, hängt an der Zählweise, an der Zahl der Touren und daran, wie gut die Gegner eingestellt sind.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/training-lohnt-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.markdown("**Die fünf Fragen dieser Seite:**\n" + "\n".join(f"{i}. {q} (`{a}`)" for i, (q, a) in enumerate(TX.KERNFRAGEN, start=1)))

with st.expander("So rechnet die Demo", expanded=True):
    st.markdown(md_tabelle(TX.SO_RECHNET_KOPF, TX.SO_RECHNET))
    st.markdown(TX.SO_RECHNET_NOTE)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider: einfach kopieren, um ein Szenario zu teilen.")

P.load_permalink_settings()
P.init_session_state_defaults()


def _fmt(namen):
    return lambda o: namen.get(o, str(o))


with st.sidebar:
    P.sidebar_presets()
    st.header("⚙️ Szenario")
    fam = st.selectbox("Familie", C.FAMILIEN_AUSWAHL, key="familie_select", format_func=_fmt(C.ANZEIGE_FAMILIE),
                       help="Das Netz ist auf gleichverteilten Instanzen mit 20 Orten trainiert; Cluster und Gitter sind für das Netz fremde Familien (Verteilungswechsel: `netz-fremde-instanzen-demo`). Das Handbeispiel hat 5 Orte.")
    seed = st.number_input("Zufalls-Seed der Instanz", *P.bounds("seed_input"), key="seed_input", step=1, help="Eine der 30 Testinstanzen der Familie (Zufalls-Seed 0 bis 29).")
    st.button("🎲 Andere Instanz", width="stretch", on_click=P.randomize_instance)
    netz_w = st.selectbox("Netz", C.NETZE, key="netz_select", format_func=lambda o: "beide" if o == "beide" else C.NETZ_NAMEN[o], help="Zeigernetz (Pointer Network, 12 480 Parameter) oder Merkmalsnetz (145 Parameter), vorgerechnet.")
    k = st.select_slider("Touren k (Budget = k × 190 Kandidatenbewertungen)", options=C.K_STUFEN, key="k_select", help="Eine Tour kostet 190 Kandidatenbewertungen bei 20 Orten; k Touren das k-Fache.")
    einst = st.selectbox("Gegner-Einstellung", C.EINSTELLUNGEN, key="einstellung_select", format_func=_fmt(C.EINSTELLUNG_NAMEN), help="Standard, die auf 20 anderen Instanzen abgestimmte Einstellung, oder beide nebeneinander.")
    st.markdown("**Instanz (🧭 E0)**")
    verfahren_w = st.selectbox("Tour auf der Karte", C.GEGNER + C.KONTROLLEN, key="verfahren_select", format_func=lambda o: {**C.GEGNER_NAMEN, **C.KONTROLL_NAMEN}[o])
    st.markdown("**Einstellung (🔬 E1)**")
    gegner_w = st.selectbox("Gegner", C.GEGNER, key="gegner_select", format_func=_fmt(C.GEGNER_NAMEN))
    st.markdown("**Live-Rechnung (🔬 E1 und E2)**")
    live_w = st.radio("Gegner live nachrechnen", ["aus", "ein"], key="live_check", horizontal=True, help="Rechnet die Gegner mit denselben Instanzen und Zufalls-Seeds neu; höchstens 1 000 000 Kandidatenbewertungen je Klick.")
    live_inst = st.slider("Instanzen live", *P.bounds("live_inst_slider"), key="live_inst_slider")
    live_seeds = st.slider("Zufalls-Seeds live", *P.bounds("live_seeds_slider"), key="live_seeds_slider")
    st.markdown("**Budget (🔬 E2)**")
    rang_w = st.radio("Rangtest zeigen", ["ein", "aus"], key="rang_check", horizontal=True)
    st.markdown("**Kontrollgegner (🔬 E3)**")
    kontroll_m = st.slider("Instanzen", *P.bounds("kontroll_slider"), key="kontroll_slider")
    verb_w = st.radio("mit Verbesserung (2-opt + Or-opt bis Lokalminimum)", ["aus", "ein"], key="verb_check", horizontal=True)
    st.markdown("**Gesamtkosten (🔬 E4)**")
    modus_w = st.selectbox("Netz-Modus", C.MODI, key="modus_select", format_func=_fmt(C.MODUS_NAMEN), help="Greedy: eine Tour; Sampling: k Touren (Touren k aus der Seitenleiste); Mehrfachstart: 20 Touren.")
    gegner4_w = st.selectbox("Gegner", C.VARIANTEN, key="gegner4_select", format_func=X.variante_name)
    n_w = st.select_slider("Gelöste Instanzen N", options=C.N_STUFEN, key="n_select")
    einstell_w = st.radio("Einstellkosten des Gegners mitzählen", ["ein", "aus"], key="einstell_check", horizontal=True)
    st.markdown("**Ausblick (🔬 E5)**")
    spalten_w = st.selectbox("Spalten", C.SPALTEN, key="spalten_select")

P.sync_query_params({sk: st.session_state[sk] for sk in P.SETTING_SPECS})

fr = _frozen()
tab = _netz()
i_inst = int(seed)
netze = ["zeiger", "merkmal"] if netz_w == "beide" else [netz_w]
einst_urteil = "standard" if einst == "standard" else "tuned"
hand = fam == C.FAMILIE_HAND

# ---------------------------------------------------------------------------------------------------------------------------------------------
# E0: Primäransicht
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.markdown("## 🧭 Eine Instanz, alle Verfahren")
if hand:
    h = _hand()
    st.caption("Handbeispiel: fünf Orte, von Hand nachrechenbar (Rechteck 6 × 8 mit Mittelpunkt, alle Abstände ganzzahlig).")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(V.karte(h["punkte"], h["fi"], h["opt_tour"], "Farthest Insertion", C.FARBEN["fi_mehrfach"]), width="stretch", key="hand_karte")
    with c2:
        st.markdown(md_tabelle(["Verfahren", "Länge", "Lücke", "K"], [
            ["Nächster Nachbar ab Ort 0 (Tour " + "-".join(map(str, h["nn"])) + ")", E.de(h["nn_laenge"], 0), pct(h["luecke_nn"]), h["k_nn"]],
            ["Farthest Insertion (Tour " + "-".join(map(str, h["fi"])) + ")", E.de(h["fi_laenge"], 0), pct(100 * (h["fi_laenge"] - h["opt"]) / h["opt"]), h["k_fi"]],
            ["Zufallstour im Mittel", E.de(h["zufall_mittel"], 0), pct(100 * (h["zufall_mittel"] - h["opt"]) / h["opt"]), 1],
            ["Optimum (Held-Karp)", E.de(h["opt"], 0), pct(0.0), E.zahl(held_karp_uebergaenge(5)) + " Übergänge"],
        ]))
        st.markdown(f"Ein 2-opt-Zug auf der Nächster-Nachbar-Tour (Positionen 0 und 2) ändert die Länge um {E.de(h['delta_0_2'], 0)}; er führt auf die Tour des Einfügeverfahrens. "
                    f"Eine Prüfrunde bewertet {kandidaten_M(5)} Zugkandidaten ({h['kandidaten_2opt']} davon 2-opt; einige führen auf dieselbe Tour). Eine Konstruktion kostet n (n − 1) / 2 = {konstruktion_K(5)} Kandidatenbewertungen.")
    st.info("Für das Handbeispiel gibt es keine eingefrorene Messung: die Abschnitte E1 bis E5 melden „keine Messung für 5 Orte“. Wählen Sie eine der drei Familien mit 20 Orten.")
else:
    ctx0, Dl0, punkte0 = X.instanz(fam, i_inst)
    opt0 = fr["wahrheit"][fam][i_inst]
    with st.spinner(f"Gegner live: 6 Varianten × {live_seeds} Zufalls-Seeds × bis zu 24 320 Kandidatenbewertungen …"):
        lv = _live_verlauf(fam, i_inst, int(live_seeds))
    arten = ["std", "tuned"] if einst == "beide" else (["std"] if einst == "standard" else ["tuned"])
    kurven = {}
    for g in C.GEGNER:
        for art in arten:
            v = f"{g}_{art}"
            kurven[X.variante_name(v)] = (C.FARBEN[g], art == "std" and einst == "beide", [(budget_K(C.N, kk), float(np.mean(lv[v][kk]["gap"]))) for kk in C.K_STUFEN])
    for art in ("nn", "fi"):
        v = f"{art}_mehrfach"
        kurven[X.variante_name(v)] = (C.FARBEN[v], False, [(budget_K(C.N, kk), float(np.mean(fr["kontrolle"][fam][i_inst][v][str(kk)]))) for kk in C.K_STUFEN])
    netz_pts = []
    for nz in netze:
        for kk in C.K_STUFEN:
            p = X.netz_punkt(nz, fam, X.netz_modus_fuer(kk), kk, tab)
            if p:
                netz_pts.append((("Greedy" if kk == 1 else f"Sampling {kk}"), p["K"], float(p["seeds"][:, i_inst].mean()), C.NETZ_NAMEN[nz]))
        p = X.netz_punkt(nz, fam, "mehrfach", 20, tab)
        if p:
            netz_pts.append(("Mehrfachstart", p["K"], float(p["seeds"][:, i_inst].mean()), C.NETZ_NAMEN[nz]))
    c1, c2 = st.columns([1, 1])
    hk_key = f"hk_{fam}_{i_inst}"
    with c1:
        art_k = "std" if einst == "standard" else "tuned"
        if verfahren_w in C.GEGNER:
            tour, laenge = lv[f"{verfahren_w}_{art_k}"][k]["tour"], lv[f"{verfahren_w}_{art_k}"][k]["laenge"]
            name_t = X.variante_name(f"{verfahren_w}_{art_k}")
        else:
            art = verfahren_w.split("_")[0]
            folge = CO.verlauf_mehrfach(Dl0, art, X.UStream(X.S.derive(C.ZWECK_KONTROLLE, X.familie_index(fam), i_inst, 0, X.KONTROLL_CODE[art])))
            tour, laenge = folge[min(k, C.N) - 1][2], folge[min(k, C.N) - 1][1]
            name_t = X.variante_name(verfahren_w)
        opt_tour = _held_karp(fam, i_inst)[1] if st.session_state.get(hk_key) else None
        st.plotly_chart(V.karte(punkte0, tour, opt_tour, f"{name_t}, k = {k}", C.FARBEN[verfahren_w]), width="stretch", key="karte")
        st.caption(f"{name_t} nach {k} Touren ({E.zahl(budget_K(C.N, k))} Kandidatenbewertungen), erster Zufalls-Seed: Länge {E.de(laenge, 1)}, Lücke {pct(100 * (laenge - opt0) / opt0)}. Optimum dieser Instanz {E.de(opt0, 1)}.")
        if st.button("Held-Karp rechnen (live, etwa eine Sekunde)", key="hk_button"):
            st.session_state[hk_key] = True
            st.rerun()
        if st.session_state.get(hk_key):
            st.caption(f"Der exakte Löser bewertet {E.zahl(held_karp_uebergaenge(C.N))} Übergänge, das sind etwa {E.zahl(konstruktionen_je_held_karp(C.N))} Konstruktionen zu {konstruktion_K(C.N)} Kandidatenbewertungen (Rechnung).")
    with c2:
        st.plotly_chart(V.verlauf(kurven, netz_pts, budget_K(C.N, k)), width="stretch", key="verlauf")
        st.caption("Beste Lücke gegen Kandidatenbewertungen auf dieser einen Instanz: Gegner live (Mittel über die Zufalls-Seeds der Seitenleiste), Netz als Raute (Mittel über 5 Gewichts-Seeds, eingefroren). "
                   "Die Zählung K begünstigt das Netz; in groben Operationen liegen die Netz-Punkte weiter rechts (Abschnitt Budget).")
    zeilen = []
    for g in C.GEGNER:
        for art in arten:
            v = f"{g}_{art}"
            zeilen.append([X.variante_name(v), E.zahl(budget_K(C.N, k)), E.zahl(C.OPS_JE_KANDIDAT * budget_K(C.N, k)), pct(float(np.mean(lv[v][k]["gap"])))])
    for art in ("nn", "fi"):
        v = f"{art}_mehrfach"
        zeilen.append([X.variante_name(v), E.zahl(konstruktion_K(C.N) * min(k, C.N)), E.zahl(C.OPS_JE_KANDIDAT * konstruktion_K(C.N) * min(k, C.N)), pct(float(np.mean(fr["kontrolle"][fam][i_inst][v][str(k)])))])
    for nz in netze:
        p = X.netz_punkt(nz, fam, X.netz_modus_fuer(k), k, tab)
        zeilen.append([f"{C.NETZ_NAMEN[nz]} (vorgerechnet)", E.zahl(p["K"]), E.zahl(p["O"]), pct(float(p["seeds"][:, i_inst].mean()))] if p else [C.NETZ_NAMEN[nz], "nicht gemessen", "", ""])
    st.markdown(md_tabelle(["Verfahren bei k Touren", "K", "O", "Lücke dieser Instanz"], zeilen))
    st.caption(f"Verdikt: keines (Veranschaulichung). Der exakte Löser kostet bei {C.N} Orten etwa {E.zahl(konstruktionen_je_held_karp(C.N))} Konstruktionen je Instanz.")

st.markdown("---")


def _keine_messung():
    st.info("Keine eingefrorene Messung für 5 Orte: wähle eine Familie mit 20 Orten.")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# E1: Einstellung
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Einstellung: sind die Gegner wirklich eingestellt?")
st.caption("Kernfrage 1: kein Strohmann. Jeder Gegner hat ein festes Raster von Einstellungen; gewählt wird je Budget auf 20 anderen, gleichverteilten Instanzen (3 Läufe je Einstellung), der Standard bleibt bei Unterschieden unter 0,10 Punkten.")
if hand:
    _keine_messung()
else:
    ra = fr["raster"][gegner_w]
    kj = C.K_STUFEN.index(k)
    zeilen, fett = [], []
    for j, e in enumerate(ra["einstellungen"]):
        marken = []
        if j == ra["standard"]:
            marken.append("Standard")
        if j == ra["gewaehlt"][kj]:
            marken.append("gewählt")
        zeilen.append([E.zahl(j + 1), T.einstellung_text(gegner_w, e), pct(ra["mittel"][j][kj]), ", ".join(marken)])
        if marken:
            fett.append(j)
    st.markdown(md_tabelle(["Nr", f"Einstellung ({C.GEGNER_NAMEN[gegner_w]})", f"Lücke auf den {ra['instanzen']} Abstimmungsinstanzen bei k = {k}", ""], zeilen, fett))
    tote = [a for a, v in ra["tote_achsen"].items() if v["tot"]]
    gestrichen = C.GESTRICHEN.get(gegner_w, {})
    if tote:
        st.warning("Tote Zweige im Raster: " + ", ".join(tote) + " ändern auf keiner Abstimmungsinstanz etwas.")
    if gestrichen:
        st.caption("Gestrichene Achse: " + ", ".join(f"{a} ({' gegen '.join(map(str, w))})" for a, w in gestrichen.items()) + ": in der Standard-Einstellung der ILS auf allen Abstimmungszellen (480 Zellen: 20 Instanzen × 3 Läufe × 8 Budgets) identisch, darum aus dem Raster genommen; es gilt der Standard.")
    w = X.einstellung_wirkung(fr, gegner_w, fam, k)
    std_v, tuned_v = f"{gegner_w}_std", f"{gegner_w}_tuned"
    st.plotly_chart(V.balken_einstellung(C.K_STUFEN, [float(X.gap_gegner(fr, fam, std_v, kk).mean()) for kk in C.K_STUFEN], [float(X.gap_gegner(fr, fam, tuned_v, kk).mean()) for kk in C.K_STUFEN], gegner_w),
                    width="stretch", key="einstellung_balken")
    st.caption(f"Standard gegen eingestellt auf den {w['m']} Testinstanzen von {C.ANZEIGE_FAMILIE[fam]} (Mittel über {C.GEGNER_SEEDS} Zufalls-Seeds, eingefroren). Gewählte Einstellung bei k = {k}: {T.einstellung_text(gegner_w, w['gewaehlt'])}.")
    kind, text = E.verdict_einstellung(gegner_w, w["m_t"], w["r"], w["e_f"], k, w["m"], w["a"], w["b"], w["lo"], w["hi"], w["identisch"])
    getattr(st, kind)(text)
    st.caption(f"Einstellung kostete {E.zahl(w['e_f'])} Kandidatenbewertungen (Einstellungen × Abstimmungsinstanzen × Läufe × Budget). Die Aussagen gelten nur für die gemessene Einstellung; die Raster der Gegner sind verschieden groß (12 / 8 / 24), das Netz wurde nicht eingestellt, und die 30 Testinstanzen sind leichter als der Schnitt, die Größe einer Einstellungswirkung kann auf anderen Instanzen kleiner ausfallen.")
    if live_w == "ein":
        m_l, s_l, kost, begr, meldung = X.cap_live(k, 2, int(live_inst), int(live_seeds))
        if begr:
            st.caption(meldung)
        with st.spinner(f"Rechne {E.zahl(budget_K(C.N, k))} K × {m_l} Instanzen × {s_l} Zufalls-Seeds × 2 Einstellungen = {E.tsd(kost)} K …"):
            a_l = _live_gegner(fam, m_l, s_l, gegner_w, k, False)
            b_l = _live_gegner(fam, m_l, s_l, gegner_w, k, True)
        a_f = X.gap_gegner(fr, fam, std_v, k)[:s_l, :m_l]
        b_f = X.gap_gegner(fr, fam, tuned_v, k)[:s_l, :m_l]
        st.markdown(md_tabelle(["Live-Probe", "Standard", "eingestellt", "Tabelle: Standard", "Tabelle: eingestellt"], [[f"{m_l} Instanzen, {s_l} Zufalls-Seeds, k = {k}", pct(float(a_l.mean())), pct(float(b_l.mean())), pct(float(a_f.mean())), pct(float(b_f.mean()))]]))
        st.caption("Gleicher Code, gleiche Zufalls-Seeds: die Live-Probe muss die Tabelle bis auf die letzte Stelle treffen.")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------------------------------------
# E2: Budget
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Budget: wo schlägt das Netz die Gegner, wenn man gleich viel zählt?")
st.caption("Kernfrage 2: K (Kandidatenbewertungen) und O (grobe Operationen) nebeneinander; „das Netz gewinnt“ steht nur, wenn es auch in O gewinnt.")
if hand:
    _keine_messung()
else:
    varianten = X.varianten_liste(einst)
    g_kurven = {}
    for v in varianten:
        gname = v.rsplit("_", 1)[0]
        g_kurven[X.variante_name(v)] = (C.FARBEN[gname if gname in C.GEGNER else v], v.endswith("_std"), X.kurve(fr, fam, v))
    n_kurven = {C.NETZ_NAMEN[nz]: X.netz_kurve(nz, fam, tab) for nz in netze}
    cc1, cc2 = st.columns(2)
    with cc1:
        st.plotly_chart(V.kurvenbild(g_kurven, n_kurven, "K", 1.0, budget_K(C.N, k)), width="stretch", key="kurven_k")
    with cc2:
        st.plotly_chart(V.kurvenbild(g_kurven, n_kurven, "O", float(C.OPS_JE_KANDIDAT), None), width="stretch", key="kurven_o")
    st.caption(f"Mittlere Lücke über {C.N_TEST} Testinstanzen ({C.ANZEIGE_FAMILIE[fam]}) und {C.GEGNER_SEEDS} Zufalls-Seeds der Gegner (Gestrichelt: Standard, durchgezogen: eingestellt); Netz-Punkte: Mittel über 5 Gewichts-Seeds. "
               "Werte unter 0,01 % stehen bei 0,01 %. Rechts in O liegen die Gegner bei 8 Operationen je Kandidat.")
    for nz in netze:
        st.markdown(f"**{C.NETZ_NAMEN[nz]}**")
        arten_u = [("tuned", True)] if einst == "tuned" else ([("standard", False)] if einst == "standard" else [("tuned", True), ("standard", False)])
        for ein_art, eingestellt in arten_u:
            zf = X.zaehle_familien(fr, nz, k, ein_art, tab)
            r = zf["familien"][fam]
            if r is None:
                st.info(f"{C.NETZ_NAMEN[nz]} bei k = {k} auf {C.ANZEIGE_FAMILIE[fam]}: nicht gemessen.")
                continue
            b, bo = r["best"], r["best_o"]
            mk, mo_ = r["methoden"][b], r["methoden_o"][bo]
            kn = r["best_kontrolle"]
            kind, text = E.verdict_budget(nz, fam, k, r["K"], r["O"], X.variante_name(b), mk["v"], mk["lo"], mk["hi"], mk["klasse"], mo_["v"], mo_["klasse"], zf["z_K"], zf["z_O"], mk["m"], zf["gemessen"],
                                         obergrenze=r["obergrenze"], eingestellt=eingestellt, kontrolle=(X.variante_name(kn), r["methoden"][kn]["v"], r["methoden"][kn]["klasse"]))
            getattr(st, kind)(text)
        r = X.budget_vergleich(fr, nz, fam, k, einst, tab)
        if r is None:
            continue
        rt = X.rangtest(fr, nz, fam, k, einst_urteil, tab) if rang_w == "ein" else None
        p_w = {v: p for v, p, _ in rt["wilcoxon"]} if rt else {}
        zeilen = []
        for v in varianten:
            m = r["methoden"][v]
            mo_ = r["methoden_o"][v]
            zeilen.append([X.variante_name(v), pct(m["mittel"]), E.de_vz(m["v"]) + (f" [{E.de_vz(m['lo'])}; {E.de_vz(m['hi'])}]" if m["lo"] is not None else ""), E.KLASSEN_WORT[m["klasse"]],
                           E.de_vz(mo_["v"]), E.KLASSEN_WORT[mo_["klasse"]], (E.de(p_w[v], 4) if v in p_w else "")])
        st.markdown(md_tabelle(["Verfahren", "Lücke (K)", "Gegner − Netz in K, Punkte [95 %]", "Klasse in K", "Gegner − Netz in O", "Klasse in O", "p (Wilcoxon)"], zeilen, [varianten.index(r["best"])]))
        st.caption(f"Netz bei k = {k}: Lücke {pct(r['netz']['mittel'])}, K = {E.zahl(r['K'])}, O = {E.zahl(r['O'])}. In O bekommt der Gegner {E.zahl(r['k_gegner_o'])} Kandidatenbewertungen (= O / 8), zwischen den Stützstellen ln-linear interpoliert"
                   + (" und bei 24 320 festgehalten (höchstes gemessenes Budget)." if r["obergrenze"] else "."))
        if rt:
            st.caption(E.rangtest_zeile(rt["m"], len(rt["namen"]) - 1, rt["friedman"]["p"], [(X.variante_name(v), p, pm) for v, p, pm in rt["wilcoxon"]], rt["alpha_bonf"]))
    if live_w == "ein":
        m_l, s_l, kost, begr, meldung = X.cap_live(k, 3, int(live_inst), int(live_seeds))
        if begr:
            st.caption(meldung)
        with st.spinner(f"Rechne {E.zahl(budget_K(C.N, k))} K × {m_l} Instanzen × {s_l} Zufalls-Seeds × 3 Gegner = {E.tsd(kost)} K …"):
            zl = []
            for g in C.GEGNER:
                a_l = _live_gegner(fam, m_l, s_l, g, k, einst_urteil == "tuned")
                a_f = X.gap_gegner(fr, fam, f"{g}_{'tuned' if einst_urteil == 'tuned' else 'std'}", k)[:s_l, :m_l]
                zl.append([C.GEGNER_NAMEN[g], pct(float(a_l.mean())), pct(float(a_f.mean()))])
        st.markdown(md_tabelle(["Live-Probe", f"live ({m_l} Instanzen, {s_l} Zufalls-Seeds)", "Tabelle (gleiche Instanzen und Zufalls-Seeds)"], zl))
    st.caption("Der „beste Gegner“ ist je Zelle auf den Testinstanzen gewählt (günstig für die Gegner); die Einstellung stammt von anderen Instanzen. Kein Lin-Kernighan, keine Don't-look-Bits.")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------------------------------------
# E3: Kontrollgegner
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Kontrollgegner: was schlägt das Netz schon bei einer Konstruktion nicht?")
st.caption("Kernfrage 3: Zufallstour, Nächster Nachbar und Farthest Insertion, einzeln und mit allen 20 Startorten, gegen das Netz bei derselben Zahl Konstruktionen.")
if hand:
    _keine_messung()
else:
    m = int(kontroll_m)
    with st.spinner(f"Rechne die Kontrollgegner auf {m} Instanzen (etwa {E.tsd(m * 20000)} Kandidatenbewertungen) …"):
        kl = _live_kontrolle(fam, m)
    nz = netze[0]
    gi = lambda f: np.array([f(x) for x in kl], dtype=np.float64)  # noqa: E731
    g_zuf, g_nn, g_nnn, g_fi, g_fin = (gi(lambda x: x["zufall"]["gap"][0]), gi(lambda x: x["nn"]["gap"]), gi(lambda x: x["nn_n"]["gap"]), gi(lambda x: x["fi"]["gap"]), gi(lambda x: x["fi_n"]["gap"]))
    n_greedy, n_mehr = X.netz_punkt(nz, fam, "greedy", 1, tab), X.netz_punkt(nz, fam, "mehrfach", 20, tab)
    if n_greedy is None or n_mehr is None:
        st.info(f"{C.NETZ_NAMEN[nz]} auf {C.ANZEIGE_FAMILIE[fam]}: nicht gemessen.")
    else:
        ng, nm = n_greedy["inst"][:m], n_mehr["inst"][:m]
        zeilen = []
        reihe = [("Zufallstour", 1, g_zuf, "zufall"), ("Nächster Nachbar", konstruktion_K(C.N), g_nn, "nn"), ("Nächster Nachbar mit 20 Starts", 20 * konstruktion_K(C.N), g_nnn, "nn_n"),
                 ("Farthest Insertion", konstruktion_K(C.N), g_fi, "fi"), ("Farthest Insertion mit 20 Starts", 20 * konstruktion_K(C.N), g_fin, "fi_n"),
                 (f"{C.NETZ_NAMEN[nz]}, Greedy", n_greedy["K"], ng, "netz"), (f"{C.NETZ_NAMEN[nz]} mit 20 Touren", n_mehr["K"], nm, "netz_n")]
        ordnung = sorted(range(len(reihe)), key=lambda j: float(np.mean(reihe[j][2])))
        rang = {j: r_ + 1 for r_, j in enumerate(ordnung)}
        for j, (name, kk, g, code) in enumerate(reihe):
            o_netz = n_greedy["O"] if code == "netz" else (n_mehr["O"] if code == "netz_n" else C.OPS_JE_KANDIDAT * kk)
            zeile = [name, E.zahl(kk), E.zahl(o_netz), pct(float(np.mean(g))), rang[j]]
            if verb_w == "ein":
                if code.startswith("netz"):
                    zv = IM.zelle(nz, fam, "mehrfach_verbessert", 20, tab) if code == "netz_n" else None
                    if zv is None:
                        zeile += ["nicht gemessen", "", "", ""]
                    else:
                        gv = np.asarray(zv["gap"])[:, :m]
                        kv, ov = np.asarray(zv["K"])[:, :m], np.asarray(zv["O"])[:, :m]
                        zeile += [pct(float(gv.mean())), E.zahl(float(kv.mean()) - kk), E.zahl(float(kv.mean())), E.zahl(float(ov.mean()))]
                else:
                    if code == "zufall":
                        ev, nach = [x["zufall"]["ev"][0] for x in kl], [x["zufall"]["nach"][0] for x in kl]
                    else:
                        ev, nach = [x[code]["ev"] for x in kl], [x[code]["nach"] for x in kl]
                    zeile += [pct(float(np.mean(nach))), E.zahl(float(np.mean(ev))), E.zahl(kk + float(np.mean(ev))), E.zahl(C.OPS_JE_KANDIDAT * (kk + float(np.mean(ev))))]
            zeilen.append(zeile)
        kopf = ["Konstruktion", "K", "O", "Lücke", "Rang"] + (["Lücke nach Verbesserung", "Zugauswertungen", "Gesamt-K", "Gesamt-O"] if verb_w == "ein" else [])
        st.markdown(md_tabelle(kopf, zeilen, [5, 6]))
        st.plotly_chart(V.balken_konstruktionen([r_[0].replace(" mit 20 ", "<br>mit 20 ") for r_ in reihe], [float(np.mean(r_[2])) for r_ in reihe],
                                                 [C.FARBEN["nn_mehrfach"], C.FARBEN["nn_mehrfach"], C.FARBEN["nn_mehrfach"], C.FARBEN["fi_mehrfach"], C.FARBEN["fi_mehrfach"], C.FARBEN[nz], C.FARBEN[nz]]),
                        width="stretch", key="kontroll_balken")
        kl_nn = ST.vergleich(g_nn, ng)["klasse"]
        kl_fi = ST.vergleich(g_fi, ng)["klasse"]
        z_nach = float(np.mean([x["zufall"]["nach"][0] for x in kl]))
        mehr = None
        if verb_w == "ein":
            zv = IM.zelle(nz, fam, "mehrfach_verbessert", 20, tab)
            if zv is not None:
                mehr = {"K": 20 * konstruktion_K(C.N), "netz": float(np.mean(nm)), "nn_n": float(np.mean(g_nnn)), "fi_n": float(np.mean(g_fin)),
                        "kl_nn": ST.vergleich(g_nnn, nm)["klasse"], "kl_fi": ST.vergleich(g_fin, nm)["klasse"]}
        kind, text = E.verdict_kontrolle(konstruktion_K(C.N), float(np.mean(g_fi)), float(np.mean(g_nn)), float(np.mean(ng)), nz, m, C.NETZ_SEEDS, kl_nn, kl_fi, float(np.mean(g_zuf)), z_nach, mehr)
        getattr(st, kind)(text)
    ref = fr["referenz"]
    mr = lambda f: float(np.mean([f(x) for x in ref]))  # noqa: E731
    st.caption(f"Referenzzeile ({len(ref)} gleichverteilte Instanzen, eingefroren): Nächster Nachbar {pct(mr(lambda x: x['nn']['gap']))}, Farthest Insertion {pct(mr(lambda x: x['fi']['gap']))}, mit 20 Starts "
               f"{pct(mr(lambda x: x['nn_n']['gap']))} und {pct(mr(lambda x: x['fi_n']['gap']))}, Zufallstour {pct(mr(lambda x: x['zufall']['gap'][0]), 1)}; nach Verbesserung bis zum Lokalminimum "
               f"{pct(mr(lambda x: x['nn']['nach']))}, {pct(mr(lambda x: x['fi']['nach']))}, {pct(mr(lambda x: x['zufall']['nach'][0]))} (Zufallstour). Eine Prüfrunde im Lokalminimum kostet {E.zahl(kandidaten_M(C.N))} Kandidatenbewertungen "
               f"(= {E.de(kandidaten_M(C.N) / konstruktion_K(C.N), 1)} Konstruktionen).")
    st.caption("Eine gelernte Kantenwertung (Heatmap) mit anschließender Suche kommt hier nicht vor; als Kontrolle wäre die reine Entfernungsrangfolge zu messen: bei DIMES Tabelle 2d (Stufe V) schließt sie 75 % "
               "des Abstands zwischen gleichverteilter und gelernter Heatmap (Rechnung aus gedruckten Zahlen, 1 000 Orte).")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------------------------------------
# E4: Gesamtkosten
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Gesamtkosten: Training plus Einsatz gegen die Zahl gelöster Instanzen")
st.caption("Kernfrage 4: ab wie vielen gelösten Instanzen zahlt sich das Training aus? Bei gleicher mittlerer Lücke; Training und Einstellen stehen getrennt von K und O des Einzelvergleichs.")
if hand:
    _keine_messung()
else:
    nz = netze[0]
    gk = X.gesamtkosten(fr, nz, modus_w, k, gegner4_w, einstell_w == "ein", "gleich", tab)
    if gk is None:
        st.info(f"{C.NETZ_NAMEN[nz]} im Modus {C.MODUS_NAMEN[modus_w]}: nicht gemessen.")
    else:
        Ns = np.logspace(0, 7, 120)
        c_n, o_n, q = gk["c_n"], gk["o_n"], gk["q"]
        e1, e2 = st.columns(2)
        e_g = gk["e_g"]
        with e1:
            cg = gk["c_g"]
            st.plotly_chart(V.break_even(Ns, K.kosten_netz(Ns, gk["E"], c_n), (K.kosten_gegner(Ns, e_g, cg) if cg is not None else np.full_like(Ns, np.nan)), "K", gk["nstar"], int(n_w)), width="stretch", key="be_k")
        with e2:
            og = gk["o_g"]
            st.plotly_chart(V.break_even(Ns, K.kosten_netz(Ns, gk["E_O"], o_n), (K.kosten_gegner(Ns, C.OPS_JE_KANDIDAT * e_g, og) if og is not None else np.full_like(Ns, np.nan)), "O", gk["nstar_o"], int(n_w)), width="stretch", key="be_o")
        N = int(n_w)
        cn_tot = gk["E"] + N * c_n
        cg_tot = None if gk["c_g"] is None else e_g + N * gk["c_g"]
        st.markdown(md_tabelle(["Posten (Kandidatenbewertungen K)", C.NETZ_NAMEN[nz], X.variante_name(gegner4_w)], [
            ["Training / Einstellen", E.tsd(gk["E"]), E.tsd(e_g) if e_g else "0 (nicht eingestellt oder nicht mitgezählt)"],
            ["Einsatz je Instanz, K", E.zahl(c_n), E.zahl(gk["c_g"]) if gk["c_g"] is not None else "nicht erreicht"],
            ["Einsatz je Instanz, O", E.zahl(o_n), E.zahl(gk["o_g"]) if gk["o_g"] is not None else "nicht erreicht"],
            [f"Gesamt bei N = {E.zahl(N)} (K)", E.tsd(cn_tot), E.tsd(cg_tot) if cg_tot is not None else ""],
            ["Verhältnis Netz : Gegner (K)", E.de(cn_tot / cg_tot, 2) if cg_tot else "", ""],
        ]))
        kind, text = E.verdict_gesamtkosten(nz, gk["E"], X.variante_name(gegner4_w), q, 30, c_n, gk["c_g"], e_g, gk["nstar"], o_n, gk["o_g"], gk["nstar_o"], gk["budget"]["status"], gk["q_min"])
        getattr(st, kind)(text)
        st.caption(f"Klasse in K: {K.klasse_nstern(gk['nstar'])}; Training des {C.NETZ_NAMEN[nz]}: {E.zahl(IM.training(nz, tab)['parameter'])} Parameter, {E.zahl(IM.training(nz, tab)['touren'])} Touren "
                   f"({IM.training(nz, tab)['schritte']} Schritte × {IM.training(nz, tab)['batch']}); ein zweiter Rechenweg (Gegner darf je Instanz c_N + (E − e) / N ausgeben) gibt N* = "
                   f"{E.zahl(gk['nstar_beta']) if gk['nstar_beta'] else 'nie'}. Das Break-even gilt für gleiche **mittlere** Lücke und sagt nichts über Rechenzeit.")

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------------------------------------
# E5: Ausblick
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Ausblick: 50 Orte (nur Tabelle)")
st.caption("Kernfrage 5: Tabelle der Nachmessung; nicht live; Training nicht in der App; Gegner bei 50 Orten nicht abgestimmt; nicht neu gemessen.")
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

aus = _json.loads((_Path(__file__).resolve().parent / "ngg_ausblick50.json").read_text(encoding="utf8"))
zl = {z["name"]: z for z in aus["zeilen"]}
kopf5 = ["Verfahren"] + (["K"] if spalten_w in ("K und O", "K") else []) + (["O"] if spalten_w in ("K und O", "O") else []) + ["Lücke", "Referenz gefunden"]
zeilen5 = []
for z in aus["zeilen"]:
    zeilen5.append([z["name"]] + ([E.zahl(z["K"])] if "K" in kopf5 else []) + ([E.zahl(z["O"])] if "O" in kopf5 else []) + [pct(z["gap"]), z["ref"] or ""])
st.markdown(md_tabelle(kopf5, zeilen5))
ex = aus["exakt"]
lo_w, hi_w = ST.wilson(ex["bewiesen"], ex["gesamt"])
st.markdown(f"**Der exakte Löser:** CP-SAT beweist {ex['bewiesen']} von {ex['gesamt']} Instanzen als optimal (Wilson-Intervall [{E.de(lo_w, 1)}; {E.de(hi_w, 1)}] %, eigene Rechnung), Median {E.de(ex['median_s'], 1)} s je Instanz (Größenordnung); "
            f"GLS-Lauf A gleich Lauf B auf {ex['gls_a_gleich_b']} von {ex['gesamt']}; die Referenz aus GLS, Neustarts und ILS lag auf {ex['referenz_ueber_optimum']} der {ex['bewiesen']} bewiesenen Instanzen über dem Optimum "
            f"(im Mittel {E.de(ex['referenz_ueber_optimum_mittel'], 2)} % dort). OR-Tools in Standardeinstellung ist als einzige Referenz nicht genug (Accorsi, Lodi und Vigo, Stufe A, als Leitlinie).")
kind, text = E.verdict_ausblick(aus["instanzen"], zl["Zeigernetz, Greedy (4 000 Schritte, 5 Gewichts-Seeds)"]["gap"], zl["Nächster Nachbar"]["gap"], zl["Farthest Insertion"]["gap"],
                                zl["Nächster Nachbar + 2-opt + Or-opt"]["gap"], zl["Nächster Nachbar + 2-opt + Or-opt"]["K"], ex["bewiesen"], ex["gesamt"])
getattr(st, kind)(text)
tr = aus["training"]
st.caption(f"Training bei 50 Orten: {E.zahl(tr['schritte'])} Schritte × {tr['batch']} Touren, etwa {E.de(tr['minuten'], 1)} min (Größenordnung) und nicht ausgelernt ({E.de(tr['lange_gap'], 1)} % nach {E.zahl(tr['lange_schritte'])} Schritten, ein Zufalls-Seed).")
st.caption(aus["hinweis"])

st.markdown("---")

# ---------------------------------------------------------------------------------------------------------------------------------------------
# Grenzen, Formeln, Quellen
# ---------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🚧 Wo die Annahmen enden")
st.markdown(TX.ASSUMPTIONS_MARKDOWN)
st.markdown(TX.WEITERLESEN)

st.markdown("---")
with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/training-lohnt-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Orte mit Abständen, ein trainiertes Netz, das eine Tour baut, und klassische Verfahren als Gegner. Gesucht ist, bei gleicher mittlerer Lücke die Zahl gelöster Instanzen $N^{\ast}$, ab der die Gesamtkosten des Netzes (Training plus Einsatz) nicht mehr über denen des Gegners (Einstellen plus Einsatz) liegen.

| Symbol | Bedeutung |
|---|---|
| $n$, $k$ | Zahl der Orte, Zahl der Touren (Budget in Konstruktionen) |
| $K$, $B$ | Kandidatenbewertungen; Budget $B$ in Kandidatenbewertungen |
| $O$ | grobe Operationen |
| $L_i$, $L_i^{\ast}$ | Länge der gefundenen Tour und exakte Länge der Instanz $i$ |
| $g_i$, $\Delta_i$ | Lücke in Prozent; gepaarter Unterschied Gegner minus Netz (positiv: Netz besser) |
| $\beta$, $q$ | Budget des Gegners in Kandidatenbewertungen, mittlere Lücke in Prozent |
| $c_G(q)$ | Budget, das der Gegner für die Lücke $q$ braucht |
| $E_N$, $e_G$ | Training des Netzes, Einstellen des Gegners (beide einmalig) |
| $c_N$, $c_G$ | Einsatz je Instanz von Netz und Gegner |
| $N$, $N^{\ast}$ | Zahl gelöster Instanzen, Break-even (Gewinnschwelle) |
| $d$ | Einbettungsbreite des Zeigernetzes |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/training-lohnt-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    for text, formel in TX.FORMELN:
        st.markdown(text)
        if formel:
            st.markdown("$$" + formel + "$$")
    st.markdown(TX.FORMEL_SYMBOLE)
    st.markdown(TX.QUELLEN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Neuronale kombinatorische Optimierung](https://sebastianhanisch.net/konzepte-neuronale-kombinatorische-optimierung.html)."
)
