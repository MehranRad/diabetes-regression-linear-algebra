"""Static diagnostic figures."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error
from .data import engineer, Xall, Xtr, ytr, Xte, yte, FEATS13
from .models import MODELS, poly


def figure_coefs():
    fig = make_subplots(1, 2, subplot_titles=("Ridge coefficients (standardized)", "Lasso coefficients (sparse)"))
    for i, k in enumerate(["Ridge (deg 1)", "Lasso (deg 1)"], 1):
        fig.add_bar(x=FEATS13, y=MODELS[k].best_estimator_[-1].coef_, row=1, col=i, showlegend=False)
    return fig.update_layout(height=350, margin=dict(t=40, b=10))


def figure_corr():
    C = engineer(Xall).corr().round(2)
    return go.Figure(go.Heatmap(z=C.values, x=C.columns, y=C.columns, zmin=-1, zmax=1, colorscale="RdBu_r")).update_layout(
        title="Correlation matrix (multicollinearity: tc/ldl/hdl/tch)", height=420, margin=dict(t=40))


def figure_validation():
    degs, tr, cv = [1, 2, 3, 4], [], []
    for d in degs:
        g = poly(d, np.logspace(-2, 5, 15)).fit(Xtr, ytr)
        tr.append(mean_squared_error(ytr, g.predict(Xtr)) ** .5); cv.append(-g.best_score_)
    return go.Figure([go.Scatter(x=degs, y=tr, name="Train RMSE", mode="lines+markers"),
                      go.Scatter(x=degs, y=cv, name="5-fold CV RMSE", mode="lines+markers")]).update_layout(
        title="Validation curve: polynomial degree (Ridge-tuned)", xaxis_title="degree", yaxis_title="RMSE",
        height=350, margin=dict(t=40))


def figure_residuals(name):
    p = MODELS[name].predict(Xte); r = yte - p
    fig = make_subplots(1, 2, subplot_titles=("Residuals vs fitted (test)", "Residual histogram"))
    fig.add_scatter(x=p, y=r, mode="markers", row=1, col=1, showlegend=False)
    fig.add_histogram(x=r, row=1, col=2, showlegend=False)
    return fig.update_layout(height=320, margin=dict(t=40))
