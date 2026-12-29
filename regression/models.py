"""Linear (OLS, Ridge, Lasso) and non-linear (Poly 2/3, Kernel Ridge, SVR) regression models."""
import numpy as np, pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.compose import TransformedTargetRegressor as TTR
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from .data import engineer, Xtr, Xte, ytr, yte


def pre(): return [FunctionTransformer(engineer), StandardScaler()]
def gs(est, grid): return GridSearchCV(est, grid, cv=5, scoring="neg_root_mean_squared_error")
def poly(d, grid):
    return gs(make_pipeline(*pre(), PolynomialFeatures(d, include_bias=False), Ridge()), {"ridge__alpha": grid})


MODELS = {
    "OLS (deg 1)": make_pipeline(*pre(), LinearRegression()),
    "Ridge (deg 1)": gs(make_pipeline(*pre(), Ridge()), {"ridge__alpha": np.logspace(-2, 3, 20)}),
    "Lasso (deg 1)": gs(make_pipeline(*pre(), Lasso(max_iter=50000)), {"lasso__alpha": np.logspace(-3, 1, 20)}),
    "Poly deg 2 + Ridge": poly(2, np.logspace(0, 4, 15)),
    "Poly deg 3 + Ridge": poly(3, np.logspace(1, 5, 15)),
    "Kernel Ridge (RBF)": gs(TTR(make_pipeline(*pre(), KernelRidge(kernel="rbf")), transformer=StandardScaler()),
                             {"regressor__kernelridge__alpha": [0.03, 0.1, 0.3, 1],
                              "regressor__kernelridge__gamma": [0.003, 0.01, 0.03]}),
    "SVR (RBF)": gs(TTR(make_pipeline(*pre(), SVR()), transformer=StandardScaler()),
                    {"regressor__svr__C": [0.3, 1, 3, 10], "regressor__svr__gamma": [0.005, 0.02, 0.07]}),
}


def adj_r2(r2, n, p): return np.nan if n - p - 1 <= 0 else 1 - (1 - r2) * (n - 1) / (n - p - 1)


def regression_metrics(y_true, y_pred):
    """RMSE, MAE and R² of a prediction, in the target's original units."""
    return {"RMSE": mean_squared_error(y_true, y_pred) ** .5,
            "MAE": mean_absolute_error(y_true, y_pred),
            "R²": r2_score(y_true, y_pred)}


# Kernel Ridge and SVR do not fit a fixed set of p coefficients, so the
# adjusted R² formula (which counts coefficients) does not apply to them.
NO_ADJ_R2 = {"Kernel Ridge (RBF)", "SVR (RBF)"}


def n_cols(model):
    est = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    if isinstance(est, TTR): est = est.regressor_
    return est[:-1].transform(Xtr.iloc[:2]).shape[1]           # columns of the design matrix (without intercept)


def fit_all():
    rows = {}
    for name, m in MODELS.items():
        m.fit(Xtr, ytr)
        cv = -m.best_score_ if hasattr(m, "best_score_") else \
            -cross_val_score(m, Xtr, ytr, cv=5, scoring="neg_root_mean_squared_error").mean()
        ptr, pte, p = m.predict(Xtr), m.predict(Xte), n_cols(m)
        train, test = regression_metrics(ytr, ptr), regression_metrics(yte, pte)
        rows[name] = {"p (design columns)": p, "CV RMSE": cv,
                      "Train RMSE": train["RMSE"], "Test RMSE": test["RMSE"],
                      "Test MAE": test["MAE"], "Train R²": train["R²"],
                      "Test R²": test["R²"],
                      "Adj. R² (train)": np.nan if name in NO_ADJ_R2 else adj_r2(train["R²"], len(ytr), p)}
    return pd.DataFrame(rows).T
