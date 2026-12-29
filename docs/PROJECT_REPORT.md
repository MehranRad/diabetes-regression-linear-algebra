# Project Report — Regression in Healthcare (Linear Algebra)

## 1. Problem

Predict a quantitative measure of diabetes progression one year after baseline
measurement, from baseline clinical variables, and use the project to show
regression as applied linear algebra: design matrix, orthogonal projection,
matrix factorizations, conditioning and regularization — not just a library
call.

## 2. Data

- Source: Efron, Hastie, Johnstone & Tibshirani (2004), *Least Angle
  Regression*, Annals of Statistics; loaded via
  `sklearn.datasets.load_diabetes(scaled=False)` so values stay in raw
  clinical units. 442 real patients, no missing values, no synthetic rows.
- Raw inputs (10): `age`, `sex` (coded 1/2; the source does not state which
  is which), `bmi`, `bp` (mean arterial pressure), `tc`, `ldl`, `hdl`,
  `tch` (cholesterol/HDL ratio), `ltg` (log triglycerides), `glu` (fasting
  glucose).
- Engineered inputs (3): `ldl_hdl = ldl/hdl`, `bmi_x_bp = bmi·bp`,
  `bmi_x_ltg = bmi·ltg` — lipid ratio and obesity interaction terms motivated
  by metabolic syndrome. Total: 13 model inputs.
- Split: 80/20 train/test (353/89), `random_state=42`, defined once in
  `regression/data.py` and shared by the report, dashboard, notebook and
  tests.

## 3. Methodology

### 3.1 Least squares as linear algebra

With standardized features and an intercept column, the design matrix is
$A \in \mathbb{R}^{353 \times 14}$ and OLS solves
$\min_\beta \|y - A\beta\|^2$. `regression/linalg.py` implements and compares
three solvers:

- normal equations $\hat\beta = (A^TA)^{-1}A^Ty$;
- QR factorization, $R\hat\beta = Q^Ty$;
- SVD, $\hat\beta = V\Sigma^{-1}U^Ty$ (near-zero singular values dropped,
  giving the minimum-norm solution on rank-deficient inputs).

It also forms the hat matrix $H = UU^T$ and verifies the projection
identities, computes $\operatorname{cond}(A)$ and
$\operatorname{cond}(A^TA) = \operatorname{cond}(A)^2$, and the variance
inflation factors $\mathrm{VIF}_j = [R^{-1}]_{jj}$ from the feature
correlation matrix.

### 3.2 Models and evaluation protocol

Seven models (`regression/models.py`), each a scikit-learn pipeline of
[feature engineering → standardization → estimator], so preprocessing is
fitted inside every cross-validation fold and cannot leak:

1. OLS (degree 1)
2. Ridge (degree 1), $\alpha$ by 5-fold CV over $10^{-2}\dots10^{3}$
3. Lasso (degree 1), $\alpha$ by 5-fold CV over $10^{-3}\dots10^{1}$
4. Polynomial degree 2 + Ridge (104 design columns)
5. Polynomial degree 3 + Ridge (559 design columns)
6. Kernel Ridge (RBF), standardized target
7. SVR (RBF), standardized target

Hyperparameters are chosen by 5-fold CV RMSE on the training set only; the
test set is used once, for the final table (RMSE, MAE, R², adjusted R²).
Two caveats are stated wherever the table appears: CV RMSE of tuned models is
slightly optimistic because the same CV selected the hyperparameters, and
adjusted R² is undefined for Kernel Ridge/SVR (no fixed coefficient count)
and for degree 3 ($p = 559 > n = 353$), so it is reported as NaN there.

### 3.3 Dashboard

`app.py` trains the seven models and serves a Dash/Plotly dashboard
(`regression/dashboard.py`): a 3D surface of any selected model over two
chosen clinical variables (remaining variables fixed at slider values), an
optional translucent OLS hyperplane overlay, train/test patient points,
vertical residual lines $y - \hat y$, a virtual-patient panel with sliders in
clinical units and all seven predictions, the comparison table, residual
diagnostics, coefficient bars, a validation curve over polynomial degree
1–4, and the correlation heatmap. The surface is a 2D slice of a 13-input
model; residual lines end at each patient's own prediction, which is not
necessarily on the displayed slice.

## 4. Results (verified by execution, seed 42)

| Model | p | CV RMSE | Train RMSE | Test RMSE | Test MAE | Train R² | Test R² | Adj. R² (train) |
|---|---|---|---|---|---|---|---|---|
| OLS (deg 1) | 13 | 55.850 | 53.066 | 52.867 | 41.785 | 0.537 | 0.472 | 0.519 |
| Ridge (deg 1) | 13 | 55.537 | 53.666 | 53.306 | 42.947 | 0.526 | 0.464 | 0.508 |
| Lasso (deg 1) | 13 | 55.387 | 53.316 | 53.145 | 42.416 | 0.532 | 0.467 | 0.514 |
| Poly deg 2 + Ridge | 104 | 58.042 | 51.037 | 51.117 | 41.044 | 0.571 | 0.507 | 0.392 |
| Poly deg 3 + Ridge | 559 | 63.067 | 56.747 | 59.189 | 48.988 | 0.470 | 0.339 | NaN |
| Kernel Ridge (RBF) | 13 | 55.544 | 53.245 | 52.542 | 42.286 | 0.533 | 0.479 | NaN |
| SVR (RBF) | 13 | 55.796 | 53.299 | 52.986 | 42.297 | 0.532 | 0.470 | NaN |

Chosen hyperparameters: Ridge $\alpha \approx 48.33$, Lasso
$\alpha \approx 0.546$, Poly-2 Ridge $\alpha = 100$, Poly-3 Ridge
$\alpha \approx 7196.86$, Kernel Ridge $\alpha = 0.3$, $\gamma = 0.003$,
SVR $C = 1$, $\gamma = 0.005$.

Linear-algebra checks on the training design matrix:

- $\max|\hat\beta_{NE} - \hat\beta_{QR}| = 4.69\times10^{-12}$,
  $\max|\hat\beta_{NE} - \hat\beta_{SVD}| = 4.62\times10^{-12}$;
- $\operatorname{cond}(A) = 47.98$,
  $\operatorname{cond}(A^TA) = 2301.9$;
- $\operatorname{trace}(H) = 14.0000$,
  $\|H^2 - H\| = 3.93\times10^{-15}$,
  $\|A^Te\| = 2.84\times10^{-11}$;
- largest VIFs: `bmi_x_ltg` 250.5, `bmi_x_bp` 122.4, `bmi` 122.0,
  `tc` 67.8, `ldl` 60.9, `ltg` 54.1.

Coefficients (standardized): the largest OLS coefficients are `bmi_x_bp`
(+66.5), `tc` (−41.1), `bmi` (−30.6), `ltg` (+26.4), `bp` (−21.1) and
`bmi_x_ltg` (+20.6). Lasso keeps `bmi_x_bp`, `ltg`, `tc`, `ldl_hdl`,
`bmi_x_ltg`, `sex`, `glu`, `hdl`, `age` and drops `bmi`, `bp`, `ldl`, `tch`.

## 5. Interpretation and conclusions

- All 13-column models perform almost identically (test R² 0.46–0.48);
  non-linearity gives no clear advantage on this data.
- Polynomial degree 2 has the best test figures (RMSE 51.12, R² 0.507) but
  worse CV RMSE than OLS (58.04 vs 55.85) and far lower adjusted R²
  (0.392 vs 0.519). With 89 test patients the difference is within noise, so
  the correct claim is "comparable", not "better".
- Polynomial degree 3 overfits: 559 columns on 353 patients, worst test
  RMSE (59.19) despite Ridge shrinkage.
- The performance ceiling here is around R² ≈ 0.5 with baseline measurements
  of 442 patients; about half the variance is unexplained.
- Multicollinearity is the main statistical weakness. The product features
  were built from uncentered variables, making them near-multiples of `bmi`
  (VIF ≈ 122–250), and the lipid variables are correlated by construction.
  This explains the counterintuitive negative OLS signs for `bmi` and `tc`
  and why Lasso can drop `bmi` without BMI being unimportant — its
  information survives inside the interaction terms. Triglycerides and the
  obesity interactions are the robust signals, consistent with metabolic
  syndrome.
- Numerically, $\operatorname{cond}(A) \approx 48$ is mild, but forming
  $A^TA$ squares it to ≈2302 — the concrete reason QR/SVD solvers are
  preferred over the normal equations even though all three agree here.

## 6. Limitations

- Single 2004 cohort, small sample, small test set; no treatment history or
  follow-up variables; associations are predictive, not causal.
- Uncentered interaction features inflate VIFs; centering before multiplying
  is the obvious improvement.
- Polynomial columns are not re-standardized before Ridge, so the penalty is
  uneven across polynomial terms.
- Tuned models' CV scores are mildly optimistic (same CV used for selection);
  nested CV or repeated splits would give stricter estimates.
- `sex` coding (1/2) is undocumented in the source and treated as numeric.

## 7. Verification

- `python report.py` reproduces every number in Section 4.
- `python -m pytest` — 18 tests covering solver correctness (exact recovery,
  agreement with `numpy.linalg.lstsq`, rank-deficient SVD), projection
  properties, VIF, feature engineering, split integrity, metric formulas and
  adjusted R² edge cases.
- `notebooks/linear_regression_least_squares.ipynb` is executed end-to-end
  with the project's own functions and shows the same table and checks.
