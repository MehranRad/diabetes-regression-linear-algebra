"""Linear-algebra verification: normal equations vs QR vs SVD, hat matrix, condition number, VIF.

The small solver functions are kept separate from the printing report so the
notebook and the unit tests can call them directly on any design matrix.
"""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from .data import engineer, Xtr, ytr, FEATS13


def design_matrix(X):
    """Standardize the 13 engineered features and prepend the intercept column.

    Returns A with shape (n, 14): a column of ones followed by the
    standardized features. The scaler is fitted on X only, so callers must
    pass training data here, never the test set.
    """
    Z = StandardScaler().fit_transform(engineer(X))
    return np.c_[np.ones(len(Z)), Z]


def solve_normal_equations(A, y):
    """Solve min ||y - A b||^2 through the normal equations A^T A b = A^T y.

    Simple, but cond(A^T A) = cond(A)^2, so this is the least stable of the
    three solvers here. Raises numpy.linalg.LinAlgError if A^T A is singular.
    """
    return np.linalg.solve(A.T @ A, A.T @ y)


def solve_qr(A, y):
    """Solve the least-squares problem from the QR factorization A = Q R."""
    Q, R = np.linalg.qr(A)
    return np.linalg.solve(R, Q.T @ y)


def solve_svd(A, y):
    """Solve the least-squares problem from the SVD A = U diag(s) V^T.

    Singular values at (numerical) zero are dropped instead of inverted, so
    a rank-deficient A gives the minimum-norm solution, like numpy's pinv.
    """
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    tol = max(A.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    inv_s = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    return Vt.T @ (inv_s * (U.T @ y))


def hat_matrix(A):
    """H = U U^T from the thin SVD: the orthogonal projector onto col(A)."""
    U, _, _ = np.linalg.svd(A, full_matrices=False)
    return U @ U.T


def variance_inflation_factors(Z, names):
    """VIF_j = [R^-1]_jj where R is the correlation matrix of the columns of Z."""
    return pd.Series(np.diag(np.linalg.inv(np.corrcoef(Z.T))), index=names).sort_values(ascending=False)


def linear_algebra_checks(A=None, y=None):
    """Run the checks on the training design matrix (or on a supplied A, y).

    Returns a dict of plain numbers plus the VIF series, so the notebook can
    show the same values the console report prints.
    """
    if A is None:
        A, y = design_matrix(Xtr), np.asarray(ytr, dtype=float)
    y = np.asarray(y, dtype=float)
    b_ne, b_qr, b_svd = (solve_normal_equations(A, y), solve_qr(A, y), solve_svd(A, y))
    _, s, _ = np.linalg.svd(A, full_matrices=False)
    H = hat_matrix(A)
    e = y - H @ y
    return {
        "shape": A.shape,
        "b_normal_equations": b_ne,
        "b_qr": b_qr,
        "b_svd": b_svd,
        "max_abs_ne_qr": float(abs(b_ne - b_qr).max()),
        "max_abs_ne_svd": float(abs(b_ne - b_svd).max()),
        "cond_A": float(s[0] / s[-1]),
        "cond_AtA": float((s[0] / s[-1]) ** 2),
        "trace_H": float(np.trace(H)),
        "idempotence_error": float(np.linalg.norm(H @ H - H)),
        "residual_orthogonality": float(np.linalg.norm(A.T @ e)),
        "vif": variance_inflation_factors(A[:, 1:], FEATS13),
    }


def linear_algebra_report():
    c = linear_algebra_checks()
    print("\n=== LINEAR ALGEBRA CHECKS (13 features + intercept, standardized) ===")
    print(f"design matrix A shape            : {c['shape']}")
    print(f"max |b_NE-b_QR|, |b_NE-b_SVD|    : {c['max_abs_ne_qr']:.2e}, {c['max_abs_ne_svd']:.2e}")
    print(f"cond(A) = s_max/s_min            : {c['cond_A']:.2f}   cond(AtA) = cond(A)^2 = {c['cond_AtA']:.1f}")
    print(f"trace(H) = rank(A)               : {c['trace_H']:.4f}")
    print(f"||H@H - H||                      : {c['idempotence_error']:.2e}  (idempotent -> projection)")
    print(f"||A^T e||                        : {c['residual_orthogonality']:.2e}  (residual ⟂ column space)")
    print("Largest VIFs (multicollinearity) :\n" + c["vif"].head(6).round(1).to_string())
