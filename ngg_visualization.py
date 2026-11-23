"""Plotly-Figuren: Karte der Tour, Verlauf der Lücke gegen die Kandidatenbewertungen, Kurvenbilder in K und O, Balken, Break-even-Diagramm.

Alle Achsen fest (`fixedrange`), Achsentitel der x-Achse als Annotation in Papierkoordinaten (ein Achsentitel an der x-Achse erzeugte bei fester Höhe Konsolenmeldungen „<text> attribute y: Expected length,
-Infinity“), Legende über dem Bild, Linien einer Tour in **einer** Trace (nicht je Kante eine Annotation)."""

import math

import numpy as np
import plotly.graph_objects as go

import ngg_constants as C

FLOOR = 0.01       # Lücken unter 0,01 % stehen auf der logarithmischen Achse bei 0,01


def _fest(fig, hoehe: int, x_titel: str | None = None, y_titel: str | None = None):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True, title=y_titel)
    fig.update_layout(height=hoehe, margin=dict(l=10, r=10, t=40, b=52 if x_titel else 10), legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom"), dragmode=False)
    if x_titel:
        fig.add_annotation(xref="paper", yref="paper", x=0.5, y=0.0, yshift=-34, text=x_titel, showarrow=False, xanchor="center", yanchor="top", font=dict(size=12))
    return fig


def _tour_trace(punkte, tour, farbe, breite=3, dash=None, name=None):
    xs = [punkte[i][0] for i in list(tour) + [tour[0]]]
    ys = [punkte[i][1] for i in list(tour) + [tour[0]]]
    return go.Scatter(x=xs, y=ys, mode="lines", name=name, showlegend=name is not None, line=dict(color=farbe, width=breite, dash=dash), hoverinfo="skip")


def karte(punkte, tour=None, opt_tour=None, name_tour: str = "Tour", farbe: str = C.FARBEN["neustart"]) -> go.Figure:
    """Orte mit der Tour des gewählten Verfahrens und, wenn berechnet, dem Optimum gestrichelt."""
    seite = max(max(p[0] for p in punkte), max(p[1] for p in punkte), 1.0)
    fig = go.Figure()
    if opt_tour is not None:
        fig.add_trace(_tour_trace(punkte, opt_tour, C.FARBEN["wahrheit"], 2, "dash", "Optimum (Held-Karp)"))
    if tour is not None:
        fig.add_trace(_tour_trace(punkte, tour, farbe, 3, None, name_tour))
    fig.add_trace(go.Scatter(x=[p[0] for p in punkte], y=[p[1] for p in punkte], mode="markers+text", text=[str(i) for i in range(len(punkte))], textposition="top center",
                             marker=dict(size=8, color="#ffffff", line=dict(width=1.5, color="#444444")), showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(range=[-0.06 * seite, 1.06 * seite], showgrid=False, zeroline=False, showticklabels=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-0.06 * seite, 1.06 * seite], showgrid=False, zeroline=False, showticklabels=False)
    return _fest(fig, 460)


def _clip(y):
    return [max(v, FLOOR) for v in y]


def verlauf(kurven: dict, netz_punkte: list, k_marke: int | None = None, titel_x: str = "Kandidatenbewertungen K (logarithmisch)") -> go.Figure:
    """E0: mittlere Lücke gegen K. `kurven`: {Name: (Farbe, gestrichelt, [(K, Lücke)])}; `netz_punkte`: [(Beschriftung, K, Lücke, Netzname)]. Lücken unter 0,01 % stehen bei 0,01 %."""
    fig = go.Figure()
    for name, (farbe, dash, pts) in kurven.items():
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=_clip([p[1] for p in pts]), mode="lines+markers", name=name, line=dict(color=farbe, width=2, dash="dash" if dash else None), marker=dict(size=6)))
    for netz in dict.fromkeys(p[3] for p in netz_punkte):
        pts = [p for p in netz_punkte if p[3] == netz]
        fig.add_trace(go.Scatter(x=[p[1] for p in pts], y=_clip([p[2] for p in pts]), mode="markers", name=netz, text=[p[0] for p in pts],
                                 marker=dict(size=11, symbol="diamond", color=C.FARBEN["zeiger" if netz == C.NETZ_NAMEN["zeiger"] else "merkmal"], line=dict(width=1, color="#222222"))))
    if k_marke is not None:
        fig.add_vline(x=k_marke, line=dict(color="#888888", dash="dot", width=1))
    fig.update_xaxes(type="log", range=[math.log10(100), math.log10(60000)])
    fig.update_yaxes(type="log", range=[math.log10(FLOOR), math.log10(40)])
    fig.update_layout(legend=dict(font=dict(size=10)))
    return _fest(fig, 460, titel_x, "mittlere Lücke in % (logarithmisch)")


def kurvenbild(gegner_kurven: dict, netz_kurven: dict, einheit: str, faktor: float = 1.0, k_marke: float | None = None) -> go.Figure:
    """E2: mittlere Lücke gegen K (`einheit` K, faktor 1) oder gegen O (`einheit` O, faktor 8 für die klassischen Verfahren). `gegner_kurven`: {Name: (Farbe, gestrichelt, [(K, Lücke)])},
    `netz_kurven`: {Netzname: [(Beschriftung, K, O, Lücke)]}; Netz-Punkte stehen bei K bzw. O ihrer Zählung."""
    fig = go.Figure()
    for name, (farbe, dash, pts) in gegner_kurven.items():
        fig.add_trace(go.Scatter(x=[faktor * p[0] for p in pts], y=_clip([p[1] for p in pts]), mode="lines+markers", name=name, line=dict(color=farbe, width=2, dash="dash" if dash else None), marker=dict(size=5)))
    for netz, pts in netz_kurven.items():
        farbe = C.FARBEN["zeiger"] if netz == C.NETZ_NAMEN["zeiger"] else C.FARBEN["merkmal"]
        idx = 1 if einheit == "K" else 2
        fig.add_trace(go.Scatter(x=[p[idx] for p in pts], y=_clip([p[3] for p in pts]), mode="lines+markers", name=netz, text=[p[0] for p in pts], line=dict(color=farbe, width=2.5),
                                 marker=dict(size=11, symbol="diamond", color=farbe, line=dict(width=1, color="#222222"))))
    if k_marke is not None:
        fig.add_vline(x=k_marke, line=dict(color="#888888", dash="dot", width=1))
    if einheit == "K":
        fig.update_xaxes(type="log", range=[math.log10(100), math.log10(60000)])
    else:
        fig.update_xaxes(type="log", range=[math.log10(1000), math.log10(2.0e7)])
    fig.update_yaxes(type="log", range=[math.log10(FLOOR), math.log10(40)])
    fig.update_layout(legend=dict(font=dict(size=10)))
    return _fest(fig, 460, "Kandidatenbewertungen K (logarithmisch)" if einheit == "K" else "grobe Operationen O (logarithmisch)", "mittlere Lücke in % (logarithmisch)")


def balken_einstellung(budgets_k, werte_std, werte_tuned, name: str) -> go.Figure:
    """E1: mittlere Lücke je Budget, Standard gegen eingestellt (Prozent)."""
    x = [f"k = {k}" for k in budgets_k]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=werte_std, name="Standard", marker_color="#9aa5b1", text=[f"{v:.2f}".replace(".", ",") for v in werte_std], textposition="outside"))
    fig.add_trace(go.Bar(x=x, y=werte_tuned, name="eingestellt", marker_color=C.FARBEN[name], text=[f"{v:.2f}".replace(".", ",") for v in werte_tuned], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, max(1.0, 1.25 * max(list(werte_std) + list(werte_tuned)))])
    return _fest(fig, 340, None, "mittlere Lücke in %")


def balken_konstruktionen(namen, werte, farben) -> go.Figure:
    """E3: mittlere Lücke je Konstruktion (logarithmisch, Werte unter 0,01 % stehen bei 0,01 %)."""
    fig = go.Figure(go.Bar(x=namen, y=_clip(werte), marker_color=farben, text=[f"{v:.2f}".replace(".", ",") for v in werte], textposition="outside"))
    fig.update_yaxes(type="log", range=[math.log10(FLOOR), math.log10(1000)])
    return _fest(fig, 340, None, "mittlere Lücke in % (logarithmisch)")


def break_even(N, C_netz, C_gegner, einheit: str, nstar=None, n_marke=None) -> go.Figure:
    """E4: kumulierte Kosten gegen die Zahl gelöster Instanzen N (beide Achsen logarithmisch), Netz mit Training als Sockel, Schnittpunkt N* markiert."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(N), y=list(C_netz), mode="lines", name="Netz (Training + Einsatz)", line=dict(color=C.FARBEN["netz"], width=3)))
    fig.add_trace(go.Scatter(x=list(N), y=list(C_gegner), mode="lines", name="Gegner (Einstellen + Einsatz)", line=dict(color=C.FARBEN["neustart"], width=3)))
    if nstar is not None:
        y = float(np.interp(math.log(nstar), np.log(np.asarray(N, dtype=float)), np.asarray(C_netz)))
        fig.add_trace(go.Scatter(x=[nstar], y=[y], mode="markers+text", text=[f"N* = {nstar:,}".replace(",", " ")], textposition="top left", name="Break-even N*",
                                 marker=dict(size=12, symbol="x", color="#111111")))
    if n_marke is not None:
        fig.add_vline(x=n_marke, line=dict(color="#888888", dash="dot", width=1))
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log")
    return _fest(fig, 360, "gelöste Instanzen N (logarithmisch)", f"kumulierte Kosten in {einheit} (logarithmisch)")
