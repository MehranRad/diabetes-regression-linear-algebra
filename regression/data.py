"""Real healthcare data (Efron et al. 2004 diabetes cohort, 442 patients) + feature engineering."""
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

SEED = 42
LABELS = {"age": "Age (years)", "sex": "Sex (1/2)", "bmi": "BMI (kg/m²)", "bp": "Mean arterial BP (mmHg)",
          "tc": "Total cholesterol (S1)", "ldl": "LDL (S2)", "hdl": "HDL (S3)",
          "tch": "Chol/HDL ratio (S4)", "ltg": "log Triglycerides (S5)", "glu": "Fasting glucose (S6)"}
RAW = list(LABELS)
FEATS13 = RAW + ["ldl_hdl", "bmi_x_bp", "bmi_x_ltg"]


def load_data():
    d = load_diabetes(as_frame=True, scaled=False)          # raw clinical units, no synthetic data
    X, y = d.data.copy(), d.target.copy()
    X.columns = RAW
    return X, y


def engineer(X):
    """3 clinically motivated engineered features -> 13 model inputs.

    Row-wise only (no statistics fitted on the data), so applying it inside
    a pipeline cannot leak information between train and test rows.
    """
    if isinstance(X, pd.DataFrame) and not set(RAW) <= set(X.columns):
        raise ValueError(f"expected the 10 raw columns {RAW}, got {list(X.columns)}")
    F = pd.DataFrame(X, columns=RAW).copy()
    if (F.hdl == 0).any():
        raise ValueError("hdl must be non-zero to form the ldl/hdl ratio")
    F["ldl_hdl"] = F.ldl / F.hdl            # atherogenic lipid ratio
    F["bmi_x_bp"] = F.bmi * F.bp            # obesity x hypertension
    F["bmi_x_ltg"] = F.bmi * F.ltg          # obesity x triglycerides
    return F


Xall, yall = load_data()
Xtr, Xte, ytr, yte = train_test_split(Xall, yall, test_size=0.2, random_state=SEED)