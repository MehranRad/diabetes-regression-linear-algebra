import numpy as np
import pandas as pd
import pytest

from regression.data import RAW, FEATS13, engineer, Xall, Xtr, Xte, ytr
from regression.models import MODELS, adj_r2, n_cols, regression_metrics


def test_engineer_adds_three_features():
    F = engineer(Xall)
    assert list(F.columns) == FEATS13
    assert F["ldl_hdl"].values == pytest.approx((Xall["ldl"] / Xall["hdl"]).values)
    assert F["bmi_x_bp"].values == pytest.approx((Xall["bmi"] * Xall["bp"]).values)
    assert F["bmi_x_ltg"].values == pytest.approx((Xall["bmi"] * Xall["ltg"]).values)


def test_engineer_rejects_missing_columns_and_zero_hdl():
    with pytest.raises(ValueError):
        engineer(Xall.drop(columns=["hdl"]))
    bad = Xall.head(3).copy()
    bad.loc[bad.index[0], "hdl"] = 0.0
    with pytest.raises(ValueError):
        engineer(bad)


def test_split_is_reproducible_and_disjoint():
    assert (len(Xtr), len(Xte)) == (353, 89)
    assert set(Xtr.index).isdisjoint(Xte.index)
    assert set(Xtr.index) | set(Xte.index) == set(Xall.index)


def test_metrics_on_known_values():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert m["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    assert m["MAE"] == pytest.approx(2 / 3)
    # SSE = 4, SST = 2, so R² = 1 - 4/2 = -1 (worse than predicting the mean).
    assert m["R²"] == pytest.approx(-1.0)
    perfect = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert perfect == {"RMSE": 0.0, "MAE": 0.0, "R²": 1.0}


def test_adj_r2_known_value_and_undefined_case():
    assert adj_r2(0.5, n=101, p=10) == pytest.approx(1 - 0.5 * 100 / 90)
    assert np.isnan(adj_r2(0.5, n=20, p=19))   # n - p - 1 = 0
    assert np.isnan(adj_r2(0.5, n=20, p=25))   # p > n, as in Poly deg 3


def test_ols_pipeline_fits_raw_inputs_and_counts_columns():
    ols = MODELS["OLS (deg 1)"].fit(Xtr, ytr)
    pred = ols.predict(Xte)
    assert pred.shape == (len(Xte),)
    assert np.isfinite(pred).all()
    assert n_cols(ols) == len(FEATS13)
    # Coefficients are on the standardized 13 features.
    assert len(ols[-1].coef_) == len(FEATS13)
