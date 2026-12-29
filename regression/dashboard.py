"""Interactive 3D Dash dashboard."""
import numpy as np, pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
from .data import RAW, LABELS, Xall, yall, Xtr, Xte
from .models import MODELS
from .figures import figure_coefs, figure_corr, figure_validation, figure_residuals


FONT = "Bahnschrift, 'Barlow Semi Condensed', 'Segoe UI', sans-serif"
INK, GRID, BLUE, AMBER, RED = "#e8f0f8", "#2b3d55", "#2e8bff", "#ffb020", "#ff4d5e"


def style(fig):
    """Visual theme only: the data inside the figures is not changed."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=[BLUE, AMBER, RED],
                      font=dict(family=FONT, color=INK, size=13), hoverlabel=dict(bgcolor="#0e1621", font_color=INK))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    return fig


def panel(title, *children, cls=""):
    return html.Section([html.H2(title), *children], className=f"panel {cls}")


def build_app(results):
    names = list(MODELS)
    best = results["CV RMSE"].idxmin()          # chosen by cross-validation, not by the test set
    r = results.loc[best]
    stat = lambda v, t: html.Div([html.Strong(v), html.Span(t)], className="stat")
    table = html.Table([html.Thead(html.Tr([html.Th("Model")] + [html.Th(c) for c in results.columns])),
        html.Tbody([html.Tr([html.Td(n)] + [html.Td(str(int(v)) if c.startswith("p ") else f"{v:.3f}")
                    for c, v in row.items()], className="best" if n == best else "")
                    for n, row in results.iterrows()])])
    sl = lambda c: html.Div([html.Label(LABELS[c]),
        dcc.Slider(float(Xall[c].min()), float(Xall[c].max()),
                   step=1.0 if c == "sex" else float((Xall[c].max() - Xall[c].min()) / 100),
                   value=float(Xall[c].median()), id=f"s_{c}", marks=None, tooltip={"placement": "bottom"})],
        className="slider")
    field = lambda t, comp: html.Div([html.Label(t), comp], className="field")
    graph = lambda **kw: dcc.Graph(config={"displaylogo": False, "responsive": True}, **kw)

    app = Dash(__name__, title="Regression Lab | Diabetes")
    app.layout = html.Main([
        html.Header([
            html.Div([html.H1("Diabetes progression"),
                      html.P("Linear and non-linear regression geometry on 442 real patients")]),
            html.Div([stat(best, "Lowest CV RMSE"), stat(f"{r['CV RMSE']:.2f}", "CV RMSE"),
                      stat(f"{r['Test RMSE']:.2f}", "Test RMSE"), stat(f"{r['Test R²']:.3f}", "Test R²")],
                     className="stats")]),
        html.Div([
            panel("Controls",
                  field("X axis", dcc.Dropdown(RAW, "bmi", id="fx", clearable=False)),
                  field("Y axis", dcc.Dropdown(RAW, "ltg", id="fy", clearable=False)),
                  field("Model surface", dcc.Dropdown(names, "Poly deg 2 + Ridge", id="mdl", clearable=False)),
                  dcc.Checklist([{"label": " Residual lines (y - ŷ)", "value": "res"},
                                 {"label": " OLS hyperplane overlay", "value": "hyp"}], ["res"], id="opts")),
            panel("3D regression surface", graph(id="g3d", style={"height": "620px"}), cls="stage"),
        ], className="cockpit"),
        panel("Virtual patient", html.P("Sliders set the patient and fix the variables that are not on an axis.",
                                        className="hint"),
              html.Div([sl(c) for c in RAW], className="sliders"), html.Div(id="pred")),
        panel("Model comparison", html.P("The test set stays untouched until the final evaluation.", className="hint"),
              html.Div(table, className="scroll")),
        panel("Residual diagnostics", dcc.Dropdown(names, "Poly deg 2 + Ridge", id="rmdl", clearable=False),
              graph(id="gres", style={"height": "320px"})),
        panel("Coefficients", graph(figure=style(figure_coefs()), style={"height": "350px"})),
        html.Div([panel("Validation curve", graph(figure=style(figure_validation()), style={"height": "350px"})),
                  panel("Correlation matrix", graph(figure=style(figure_corr()), style={"height": "420px"}))], className="pair"),
    ])

    @app.callback(Output("g3d", "figure"), Output("pred", "children"), Input("fx", "value"), Input("fy", "value"),
                  Input("mdl", "value"), Input("opts", "value"), *[Input(f"s_{c}", "value") for c in RAW])
    def update(fx, fy, mdl, opts, *vals):
        opts, base = opts or [], dict(zip(RAW, vals)); m = MODELS[mdl]
        fig = go.Figure()
        if fx == fy:
            return style(fig.update_layout(title="Choose two different axes")), ""
        gx = np.linspace(*np.percentile(Xall[fx], [2, 98]), 30); gy = np.linspace(*np.percentile(Xall[fy], [2, 98]), 30)
        GX, GY = np.meshgrid(gx, gy)
        G = pd.DataFrame({c: np.full(GX.size, base[c]) for c in RAW}); G[fx], G[fy] = GX.ravel(), GY.ravel()
        fig.add_surface(x=gx, y=gy, z=m.predict(G).reshape(GX.shape), opacity=.85, colorscale=[[0, "#10306b"], [.5, BLUE], [1, "#8ff0ff"]],
                        contours=dict(x=dict(show=True, color="rgba(255,255,255,.18)"), y=dict(show=True, color="rgba(255,255,255,.18)")),
                        lighting=dict(ambient=.55, diffuse=.8, specular=.6, roughness=.35),
                        name=mdl, showscale=False)
        if "hyp" in opts and mdl != "OLS (deg 1)":
            fig.add_surface(x=gx, y=gy, z=MODELS["OLS (deg 1)"].predict(G).reshape(GX.shape), opacity=.35,
                            colorscale=[[0, RED], [1, RED]], showscale=False, name="OLS hyperplane")
        for lbl, mask, col in [("train", Xall.index.isin(Xtr.index), "#c9d7ea"),
                               ("test", Xall.index.isin(Xte.index), AMBER)]:
            fig.add_scatter3d(x=Xall[fx][mask], y=Xall[fy][mask], z=yall[mask], mode="markers", name=lbl,
                              marker=dict(size=3, color=col))
        if "res" in opts:
            yh = m.predict(Xall); lx, ly, lz = [], [], []
            for a, b, t, h in zip(Xall[fx], Xall[fy], yall, yh):
                lx += [a, a, None]; ly += [b, b, None]; lz += [t, h, None]
            fig.add_scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color="rgba(255,77,94,.45)", width=2), name="residuals")
        pt = pd.DataFrame([base]); pr = float(m.predict(pt)[0])
        fig.add_scatter3d(x=[base[fx]], y=[base[fy]], z=[pr], mode="markers", name="virtual patient",
                          marker=dict(size=10, color="#3dffb0", symbol="diamond", line=dict(color="#ffffff", width=2)))
        ax = lambda t: dict(title=t, backgroundcolor="#111c2b", showbackground=True, gridcolor=GRID, zerolinecolor=GRID)
        fig.update_layout(scene=dict(xaxis=ax(LABELS[fx]), yaxis=ax(LABELS[fy]), zaxis=ax("Disease progression"),
                                     camera=dict(eye=dict(x=1.35, y=-1.35, z=.7))), uirevision="keep",
                          margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h"))
        cards = [html.Div([html.Span(k), html.Strong(f"{float(v.predict(pt)[0]):.0f}")],
                          className="card on" if k == mdl else "card") for k, v in MODELS.items()]
        out = [html.Div([html.Span(f"Predicted progression, {mdl}"), html.Strong(f"{pr:.1f}")], className="readout"),
               html.Div(cards, className="cards")]
        return style(fig), out

    @app.callback(Output("gres", "figure"), Input("rmdl", "value"))
    def res(n): return style(figure_residuals(n))
    return app
