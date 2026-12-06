"""Customer segmentation with K-Means on value and engagement."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = ["tenure", "MonthlyCharges", "n_services"]


def choose_k(df: pd.DataFrame, k_range=range(2, 9), random_state: int = 42) -> pd.DataFrame:
    """Silhouette score for each k, to justify the number of segments."""
    X = StandardScaler().fit_transform(df[SEGMENT_FEATURES])
    sample = np.random.default_rng(random_state).choice(len(X), size=min(3000, len(X)), replace=False)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X[sample], km.labels_[sample])})
    return pd.DataFrame(rows)


def segment(df: pd.DataFrame, k: int = 4, random_state: int = 42) -> pd.DataFrame:
    """Add a `segment` column with business-readable names."""
    out = df.copy()
    X = StandardScaler().fit_transform(out[SEGMENT_FEATURES])
    out["cluster"] = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)

    profile = out.groupby("cluster")[SEGMENT_FEATURES].mean()
    t_med, m_med = out["tenure"].median(), out["MonthlyCharges"].median()

    def name(row):
        loyal = row["tenure"] >= t_med
        high = row["MonthlyCharges"] >= m_med
        if loyal and high:
            return "Loyal high-value"
        if loyal:
            return "Loyal low-spend"
        if high:
            return "New high-spend (at risk)"
        return "New low-spend"

    names = profile.apply(name, axis=1)
    # make names unique if two clusters land in the same quadrant
    names = names.where(~names.duplicated(keep=False), names + " #" + names.index.astype(str))
    out["segment"] = out["cluster"].map(names)
    return out


def segment_profile(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("segment")
        .agg(
            customers=("customerID", "count"),
            avg_tenure_months=("tenure", "mean"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
            avg_services=("n_services", "mean"),
            churn_rate=("Churn", "mean"),
            monthly_revenue=("MonthlyCharges", "sum"),
        )
        .assign(share_of_revenue=lambda d: d["monthly_revenue"] / d["monthly_revenue"].sum())
        .sort_values("churn_rate", ascending=False)
        .round(3)
    )
