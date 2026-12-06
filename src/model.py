"""Churn prediction models and business-driven decision threshold."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET

RANDOM_STATE = 42


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL_FEATURES),
    ])


def make_models() -> dict:
    return {
        "Logistic regression": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Gradient boosting": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                                   class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
    }


def split(df: pd.DataFrame):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].astype({c: str for c in CATEGORICAL_FEATURES})
    y = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def evaluate(models: dict, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in models.items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append({
            "model": name,
            "cv_roc_auc": f"{cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
            "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
            "test_pr_auc": round(average_precision_score(y_test, proba), 3),
            "precision@0.5": round(precision_score(y_test, pred), 3),
            "recall@0.5": round(recall_score(y_test, pred), 3),
            "f1@0.5": round(f1_score(y_test, pred), 3),
        })
    return pd.DataFrame(rows)


def logistic_drivers(model: Pipeline, top: int = 12) -> pd.DataFrame:
    """Coefficients of the logistic regression = direction and strength of each churn driver."""
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"feature": names, "coefficient": coefs})
    out["feature"] = out["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    out["odds_ratio"] = np.exp(out["coefficient"])
    return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index).head(top).round(3)


@dataclass
class RetentionAssumptions:
    """Business hypotheses for the retention campaign (to adapt to the real company)."""
    offer_cost: float = 50.0        # cost of the retention offer per contacted customer (e.g. discount)
    success_rate: float = 0.30      # share of real churners who stay thanks to the offer
    months_saved: int = 12          # revenue horizon kept when a churner is saved


def profit_curve(y_true, proba, monthly_charges, a: RetentionAssumptions = RetentionAssumptions()) -> pd.DataFrame:
    """Net gain of a retention campaign for each decision threshold."""
    y_true, proba, mc = np.asarray(y_true), np.asarray(proba), np.asarray(monthly_charges)
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        target = proba >= t
        saved_revenue = (mc * a.months_saved * a.success_rate)[target & (y_true == 1)].sum()
        cost = target.sum() * a.offer_cost
        rows.append({"threshold": t, "customers_contacted": int(target.sum()),
                     "churners_reached": int((target & (y_true == 1)).sum()),
                     "net_gain": round(saved_revenue - cost, 0)})
    return pd.DataFrame(rows)
