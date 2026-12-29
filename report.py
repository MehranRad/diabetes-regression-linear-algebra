"""Console report: dataset sizes, model table, best params, Lasso selection, linear-algebra checks."""
import pandas as pd
from regression.data import Xall, Xtr, Xte, RAW, FEATS13
from regression.models import MODELS, fit_all
from regression.linalg import linear_algebra_report

if __name__ == "__main__":
    res = fit_all()
    print(f"Samples: {len(Xall)} | train {len(Xtr)} | test {len(Xte)} | raw features {len(RAW)} | model inputs {len(FEATS13)}")
    print("\nDataset Preview:")
    print(Xall.head(10).to_string())

    print("\nDataset Shape:")
    print(Xall.shape)

    print("\nDataset Info:")
    Xall.info()
    print("\nModel comparison (Adj. R² is not defined for Kernel Ridge / SVR):")
    print(res.round(3).to_string())
    for k, m in MODELS.items():
        if hasattr(m, "best_params_"): print(k, "best params:", m.best_params_)
    c = pd.Series(MODELS["Lasso (deg 1)"].best_estimator_[-1].coef_, index=FEATS13)
    print("\nLasso kept (standardized coefficients):", c[c != 0].round(1).sort_values(key=abs, ascending=False).to_dict(), "| dropped:", list(c[c == 0].index))
    print("OLS top coefficients (standardized):", pd.Series(MODELS["OLS (deg 1)"][-1].coef_, index=FEATS13).round(1)
          .sort_values(key=abs, ascending=False).head(6).to_dict())
    linear_algebra_report()
