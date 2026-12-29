# Diabetes Regression — a Linear Algebra Project

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-regression-orange)
![Dash](https://img.shields.io/badge/Dash-3D%20dashboard-teal)
![License](https://img.shields.io/badge/License-MIT-green)

Predicting diabetes progression one year ahead from baseline clinical
measurements — and treating the regression as what it really is: a
least-squares problem in linear algebra, solved three different ways and
checked geometrically before any model comparison happens.

This is a course project for Linear Algebra. It is not a clinical tool, and it
is a different project from my earlier
[linear-regression-with-pytorch](https://github.com/MehranRad/linear-regression-with-pytorch)
(salary prediction with gradient descent in PyTorch): here everything is
closed-form least squares, QR/SVD factorization, projection matrices and
regularization on real patient data.

## Overview

The dataset is the diabetes cohort of Efron, Hastie, Johnstone & Tibshirani
(2004): **442 real patients**, 10 baseline variables (age, sex, BMI, mean
arterial blood pressure, total/LDL/HDL cholesterol, cholesterol/HDL ratio,
log triglycerides, fasting glucose) and a quantitative target measuring
disease progression one year later. No synthetic data.

I add three engineered features — `ldl/hdl`, `bmi × bp`, `bmi × log-triglycerides`
— for 13 model inputs, split 80/20 (353 train / 89 test, seed 42), and compare
seven models. The linear-algebra core is verified explicitly:

- the design matrix $A$ ($353 \times 14$, standardized features + intercept)
  is built by hand;
- OLS is solved via the **normal equations**, **QR** and **SVD** — the three
  coefficient vectors agree to about $5\times10^{-12}$;
- the hat matrix $H = UU^T$ is checked to be an orthogonal projection
  ($\|H^2-H\| \approx 4\times10^{-15}$, $\operatorname{trace}(H) = 14$,
  $\|A^Te\| \approx 3\times10^{-11}$);
- conditioning and multicollinearity are quantified:
  $\operatorname{cond}(A) \approx 47.98$,
  $\operatorname{cond}(A^TA) \approx 2301.9$, and VIFs up to ≈250, which is
  exactly why Ridge and Lasso are in the comparison.

## Features

- **Seven models, one honest table** — OLS, Ridge, Lasso, polynomial
  degree 2/3 + Ridge, Kernel Ridge (RBF) and SVR (RBF), hyperparameters tuned
  by 5-fold cross-validation inside pipelines (feature engineering and
  standardization fitted per fold, so no leakage), evaluated once on the
  held-out test set with RMSE, MAE, R² and adjusted R².
- **Interactive 3D dashboard** (Dash + Plotly): regression surfaces over any
  two clinical variables, the OLS hyperplane overlaid on curved models,
  residual lines from each patient to their prediction, and a
  "virtual patient" panel with sliders in real clinical units showing all
  seven models' predictions side by side.
- **Diagnostics**: Ridge/Lasso coefficient comparison, correlation heatmap,
  validation curve over polynomial degree, residual plots.
- **Executed notebook** walking through the whole analysis stage by stage:
  [`notebooks/linear_regression_least_squares.ipynb`](notebooks/linear_regression_least_squares.ipynb).
- **Unit tests** for the solvers (exact line recovery, QR/SVD agreement with
  `numpy.linalg.lstsq`, rank-deficient SVD solution, projection properties),
  metrics and feature engineering.

## Project Structure

```
.
├── app.py                  # entry point: trains models, serves the dashboard
├── report.py               # console report: metrics table + linear-algebra checks
├── notebooks/
│   └── linear_regression_least_squares.ipynb
├── docs/
│   └── PROJECT_REPORT.md   # methodology, results and conclusions
├── regression/
│   ├── data.py             # dataset, feature engineering, fixed train/test split
│   ├── models.py           # the 7 models, CV tuning, metrics
│   ├── linalg.py           # normal equations / QR / SVD, hat matrix, cond, VIF
│   ├── figures.py          # coefficient, correlation, validation, residual figures
│   ├── dashboard.py        # Dash layout and callbacks
│   └── assets/style.css    # dashboard theme
├── tests/
│   ├── test_linalg.py
│   └── test_models.py
├── requirements.txt
└── LICENSE
```

## Requirements

- Python 3.10+
- numpy, pandas, scikit-learn, plotly, dash (dashboard/report)
- matplotlib (notebook figures only)

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python app.py       # interactive 3D dashboard -> http://127.0.0.1:8050
python report.py    # console report: dataset, model table, linear-algebra checks
```

Training all seven models (including the degree-3 grid search over 559
columns) takes under a minute; the dashboard then serves the fitted models.

For the notebook, install Jupyter (`pip install jupyter`) and open
`notebooks/linear_regression_least_squares.ipynb`, or just read it on GitHub —
it is committed with its executed outputs.

Run the tests with:

```bash
pip install pytest
python -m pytest
```

## Example Output

From `python report.py` (seed 42, so this reproduces exactly):

```
Samples: 442 | train 353 | test 89 | raw features 10 | model inputs 13

                    p (design columns)  CV RMSE  Train RMSE  Test RMSE  Test MAE  Train R²  Test R²  Adj. R² (train)
OLS (deg 1)                       13.0   55.850      53.066     52.867    41.785     0.537    0.472            0.519
Ridge (deg 1)                     13.0   55.537      53.666     53.306    42.947     0.526    0.464            0.508
Lasso (deg 1)                     13.0   55.387      53.316     53.145    42.416     0.532    0.467            0.514
Poly deg 2 + Ridge               104.0   58.042      51.037     51.117    41.044     0.571    0.507            0.392
Poly deg 3 + Ridge               559.0   63.067      56.747     59.189    48.988     0.470    0.339              NaN
Kernel Ridge (RBF)                13.0   55.544      53.245     52.542    42.286     0.533    0.479              NaN
SVR (RBF)                         13.0   55.796      53.299     52.986    42.297     0.532    0.470              NaN

=== LINEAR ALGEBRA CHECKS (13 features + intercept, standardized) ===
design matrix A shape            : (353, 14)
max |b_NE-b_QR|, |b_NE-b_SVD|    : 4.69e-12, 4.62e-12
cond(A) = s_max/s_min            : 47.98   cond(AtA) = cond(A)^2 = 2301.9
trace(H) = rank(A)               : 14.0000
||H@H - H||                      : 3.93e-15  (idempotent -> projection)
||A^T e||                        : 2.84e-11  (residual ⟂ column space)
```

Reading it honestly: every 13-column model reaches test R² ≈ 0.46–0.48.
Polynomial degree 2 has the best test numbers (RMSE 51.12, R² 0.507) but a
worse CV RMSE than OLS and a much lower adjusted R², and with only 89 test
patients that gap is within noise — I would not claim it is genuinely better.
Degree 3 overfits (559 columns, 353 patients). Adjusted R² is NaN for Kernel
Ridge/SVR because they do not fit a fixed set of $p$ coefficients, and for
degree 3 because $p > n$.

## Configuration

There is no config file; the few knobs live in code, deliberately in one
place each:

- `regression/data.py`: `SEED = 42`, the 80/20 split, feature labels and the
  three engineered features.
- `regression/models.py`: the seven model definitions and their CV grids.
- `app.py`: dashboard host/port are Dash defaults (127.0.0.1:8050).

## Limitations and Future Work

- One 2004 cohort of 442 patients and an 89-patient test set: error estimates
  have wide uncertainty, and nothing here is causal or clinically usable.
- The product features are built from uncentered variables, which inflates
  VIFs (`bmi_x_ltg` ≈ 250). Centering `bmi`, `bp`, `ltg` before multiplying
  is the first fix I would make.
- Polynomial terms are not re-standardized after expansion, so the Ridge
  penalty treats the polynomial columns unevenly.
- `sex` is coded 1/2 and the source does not say which value is which, so it
  is kept as a plain numeric input.
- Possible extensions: repeated/nested cross-validation for less optimistic
  tuning estimates, bootstrap confidence intervals for the test metrics, and
  a centered-interaction variant of the feature set.
- The Dash dashboard was tested headlessly (layout and callbacks), but has not
  yet been visually tested in a browser, so layout or rendering issues may
  still show up there.

## License

MIT — see [LICENSE](LICENSE).

## Author

**Mehran Rad** — computer engineering student.
GitHub: [MehranRad](https://github.com/MehranRad)
