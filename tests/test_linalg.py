import numpy as np
import pytest

from regression.data import Xtr, FEATS13
from regression.linalg import (
    design_matrix,
    hat_matrix,
    linear_algebra_checks,
    solve_normal_equations,
    solve_qr,
    solve_svd,
    variance_inflation_factors,
)

SOLVERS = [solve_normal_equations, solve_qr, solve_svd]


@pytest.mark.parametrize("solve", SOLVERS)
def test_exact_line_recovery(solve):
    x = np.linspace(-2, 3, 25)
    A = np.c_[np.ones_like(x), x]
    y = 4.0 - 2.5 * x
    assert solve(A, y) == pytest.approx([4.0, -2.5], abs=1e-10)


@pytest.mark.parametrize("solve", SOLVERS)
def test_agrees_with_lstsq_on_random_system(solve):
    rng = np.random.default_rng(7)
    A = rng.normal(size=(60, 5))
    y = rng.normal(size=60)
    expected, *_ = np.linalg.lstsq(A, y, rcond=None)
    assert solve(A, y) == pytest.approx(expected, abs=1e-8)


def test_qr_and_svd_agree_with_each_other():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(80, 6))
    y = A @ np.arange(6.0) + rng.normal(scale=0.1, size=80)
    assert solve_qr(A, y) == pytest.approx(solve_svd(A, y), abs=1e-9)


def test_svd_solver_handles_rank_deficient_matrix():
    # Third column is exactly twice the second: A is rank deficient, so the
    # normal equations are singular but the SVD solver must still return the
    # minimum-norm solution, matching pinv.
    x = np.linspace(0, 1, 20)
    A = np.c_[np.ones_like(x), x, 2 * x]
    y = 1.0 + 3.0 * x
    assert solve_svd(A, y) == pytest.approx(np.linalg.pinv(A) @ y, abs=1e-10)
    assert A @ solve_svd(A, y) == pytest.approx(y, abs=1e-10)


def test_hat_matrix_is_orthogonal_projection():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(40, 4))
    H = hat_matrix(A)
    assert H == pytest.approx(H.T, abs=1e-12)          # symmetric
    assert H @ H == pytest.approx(H, abs=1e-12)        # idempotent
    assert np.trace(H) == pytest.approx(4.0, abs=1e-10)  # trace = rank
    y = rng.normal(size=40)
    assert A.T @ (y - H @ y) == pytest.approx(np.zeros(4), abs=1e-10)


def test_vif_of_orthogonal_columns_is_one():
    rng = np.random.default_rng(5)
    M = rng.normal(size=(50, 4))
    Q, _ = np.linalg.qr(M - M.mean(axis=0))   # centered, so correlation = I
    vif = variance_inflation_factors(Q, list("abcd"))
    assert list(vif.values) == pytest.approx([1.0]*4, abs=1e-8)


def test_design_matrix_shape_and_intercept():
    A = design_matrix(Xtr)
    assert A.shape == (len(Xtr), len(FEATS13) + 1)
    assert A[:, 0] == pytest.approx(np.ones(len(Xtr)))
    # Standardized feature columns have (numerically) zero mean.
    assert A[:, 1:].mean(axis=0) == pytest.approx(np.zeros(len(FEATS13)), abs=1e-12)


def test_linear_algebra_checks_on_training_data():
    c = linear_algebra_checks()
    assert c["shape"] == (353, 14)
    assert c["max_abs_ne_qr"] < 1e-9
    assert c["max_abs_ne_svd"] < 1e-9
    assert c["cond_AtA"] == pytest.approx(c["cond_A"] ** 2, rel=1e-12)
    assert c["trace_H"] == pytest.approx(14.0, abs=1e-9)
    assert c["residual_orthogonality"] < 1e-8
    assert list(c["vif"].index[:2]) == ["bmi_x_ltg", "bmi_x_bp"]
