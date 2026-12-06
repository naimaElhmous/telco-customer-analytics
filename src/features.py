"""Feature engineering for churn modelling and segmentation."""
import pandas as pd

from .data import SERVICE_COLS

TENURE_BINS = [-1, 6, 12, 24, 48, 72]
TENURE_LABELS = ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49-72 months"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tenure_group"] = pd.cut(out["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS)
    # number of add-on services subscribed (phone, security, backup, streaming...)
    out["n_services"] = sum(out[c].isin(["Yes", True]).astype(int) for c in SERVICE_COLS)
    out["has_internet"] = out["InternetService"] != "No"
    out["is_month_to_month"] = out["Contract"] == "Month-to-month"
    out["auto_payment"] = out["PaymentMethod"].str.contains("automatic")
    # average monthly spend over the customer's lifetime (falls back to current price for new customers)
    out["avg_monthly_spend"] = (out["TotalCharges"] / out["tenure"].where(out["tenure"] > 0)).fillna(out["MonthlyCharges"])
    return out


NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "n_services", "avg_monthly_spend"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"
