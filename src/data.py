"""Load and clean the IBM Telco Customer Churn dataset."""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Telco-Customer-Churn.csv"

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
YES_NO_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a typed, analysis-ready copy of the raw data.

    - TotalCharges is stored as text and is blank for brand-new customers (tenure = 0):
      it is converted to a number and blanks are set to 0 (they have not been billed yet).
    - Yes/No columns become booleans, SeniorCitizen becomes a boolean.
    - "No internet service" / "No phone service" are mapped to "No" for the add-on services.
    """
    out = df.copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"].str.strip(), errors="coerce").fillna(0.0)
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(bool)
    for col in YES_NO_COLS:
        out[col] = out[col].map({"Yes": True, "No": False})
    for col in SERVICE_COLS[1:]:
        out[col] = out[col].replace({"No internet service": "No", "No phone service": "No"})
    out = out.drop_duplicates(subset="customerID")
    return out


def load_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    return clean(load_raw(path))
