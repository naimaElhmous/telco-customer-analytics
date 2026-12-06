# %% [markdown]
# # Telco customer analytics: who leaves, why, and who should we call?
#
# **Business context.** A telecom operator loses about 1 customer in 4. Acquiring a new customer
# costs far more than keeping one, so the retention team wants to know:
#
# 1. **Who churns?** (descriptive analysis)
# 2. **Which customer segments do we have**, and which ones are at risk? (K-Means segmentation)
# 3. **Can we predict churn** before it happens? (classification models)
# 4. **Who should we contact**, and is the campaign profitable? (business-driven threshold)
#
# Data: IBM *Telco Customer Churn* sample dataset – 7,043 customers, 21 columns.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import RocCurveDisplay

from src.data import load_clean, load_raw
from src.features import add_features
from src.model import (RetentionAssumptions, evaluate, logistic_drivers, make_models,
                       profit_curve, split)
from src.segmentation import choose_k, segment, segment_profile

pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})
ACCENT, GREY = "#2563EB", "#CBD5E1"


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 1. Data quality and cleaning

# %%
raw = load_raw()
print(f"{raw.shape[0]:,} rows, {raw.shape[1]} columns, {raw['customerID'].duplicated().sum()} duplicate IDs")
blank_total = (raw["TotalCharges"].str.strip() == "").sum()
print(f"TotalCharges stored as text, {blank_total} blank values -> all have tenure = "
      f"{raw.loc[raw['TotalCharges'].str.strip() == '', 'tenure'].unique()}")

df = add_features(load_clean())
print(f"\nOverall churn rate: {df['Churn'].mean():.1%}")
df.head(3)

# %% [markdown]
# The 11 blank `TotalCharges` all belong to customers with `tenure = 0`: they simply have not been
# billed yet, so they are set to 0 rather than dropped.
#
# ## 2. Who churns?

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, title in zip(axes,
                          ["Contract", "tenure_group", "PaymentMethod"],
                          ["Churn rate by contract", "Churn rate by tenure", "Churn rate by payment method"]):
    rates = df.groupby(col, observed=True)["Churn"].mean().sort_values()
    colors = [ACCENT if v == rates.max() else GREY for v in rates]
    rates.plot.barh(ax=ax, color=colors)
    ax.set_title(title)
    ax.set_xlabel("churn rate")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for i, v in enumerate(rates):
        ax.text(v + 0.005, i, f"{v:.0%}", va="center")
savefig("01_churn_drivers.png")

# %%
drivers = pd.concat({
    col: df.groupby(df[col].astype(str), observed=True)["Churn"].agg(churn_rate="mean", customers="count")
    for col in ["InternetService", "TechSupport", "OnlineSecurity", "SeniorCitizen", "PaperlessBilling"]
}).round(3)
drivers

# %% [markdown]
# **Key findings**
# - **Month-to-month contracts churn ~15x more than two-year contracts** (43% vs 3%).
# - **The first 6 months are critical**: more than half of new customers leave.
# - **Electronic check** payers churn about 3x more than customers on automatic payment.
# - **Fiber optic** customers churn more, while customers with **tech support / online security**
#   churn about half as much: added services create attachment.
#
# ## 3. Customer segmentation (K-Means)
# Segments built on three behaviour variables: tenure, monthly charges and number of services.

# %%
k_scores = choose_k(df)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(k_scores["k"], k_scores["silhouette"], marker="o", color=ACCENT)
ax.set_title("Silhouette score by number of segments")
ax.set_xlabel("k")
ax.set_ylabel("silhouette")
savefig("02_choose_k.png")
k_scores.round(3)

# %% [markdown]
# k = 4 keeps a silhouette almost as good as k = 2 while giving segments the marketing team can act on.

# %%
seg = segment(df, k=4)
profile = segment_profile(seg)
profile

# %%
fig, ax = plt.subplots(figsize=(8, 5))
for name, g in seg.groupby("segment"):
    ax.scatter(g["tenure"], g["MonthlyCharges"], s=8, alpha=0.5, label=f"{name} ({g['Churn'].mean():.0%} churn)")
ax.set_xlabel("tenure (months)")
ax.set_ylabel("monthly charges ($)")
ax.set_title("Customer segments")
ax.legend(markerscale=3, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
savefig("03_segments.png")

# %% [markdown]
# The **"New high-spend (at risk)"** segment is the priority: recent customers paying high monthly
# fees, with by far the highest churn rate and a large share of monthly revenue.
#
# ## 4. Predicting churn

# %%
df_model = df.copy()
X_train, X_test, y_train, y_test = split(df_model)
models = make_models()
results = evaluate(models, X_train, X_test, y_train, y_test)
results

# %%
fig, ax = plt.subplots(figsize=(5.5, 5))
for (name, model), color in zip(models.items(), [ACCENT, "#F97316"]):
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name, curve_kwargs={"color": color})
ax.plot([0, 1], [0, 1], ls="--", color=GREY)
ax.set_title("ROC curve (test set)")
savefig("04_roc_curve.png")

# %% [markdown]
# Both models reach a ROC-AUC of about **0.84**. The logistic regression is kept: same performance,
# and its coefficients are easy to explain to business teams.

# %%
coefs = logistic_drivers(models["Logistic regression"])
fig, ax = plt.subplots(figsize=(7, 4.5))
coefs_sorted = coefs.sort_values("coefficient")
ax.barh(coefs_sorted["feature"], coefs_sorted["coefficient"],
        color=[ACCENT if c > 0 else GREY for c in coefs_sorted["coefficient"]])
ax.axvline(0, color="black", lw=0.8)
ax.set_title("What drives churn? (logistic regression coefficients)")
ax.set_xlabel("← protects from churn        increases churn →")
savefig("05_churn_drivers_model.png")

# %% [markdown]
# Reading the drivers: **fiber optic** and **month-to-month contracts** push churn up, while
# **long tenure**, **two-year contracts**, **tech support** and **online security** protect.
# *Note: `tenure`, `MonthlyCharges` and `TotalCharges` are strongly correlated
# (TotalCharges ≈ tenure × MonthlyCharges), so their individual signs must be read together, not one by one.*
#
# ## 5. Who should we call? A profitable retention campaign
#
# A model is only useful if it leads to a decision. **Assumptions (to validate with the business):**
# a retention offer costs **$50** per contacted customer, it convinces **30%** of real churners to
# stay, and a saved customer keeps paying for **12 months**.

# %%
assumptions = RetentionAssumptions(offer_cost=50, success_rate=0.30, months_saved=12)
proba = models["Logistic regression"].predict_proba(X_test)[:, 1]
curve = profit_curve(y_test, proba, X_test["MonthlyCharges"], assumptions)
best = curve.loc[curve["net_gain"].idxmax()]
contact_all = curve.iloc[0]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curve["threshold"], curve["net_gain"], marker="o", color=ACCENT)
ax.axvline(best["threshold"], ls="--", color="#F97316")
ax.set_title("Net gain of the retention campaign by decision threshold")
ax.set_xlabel("churn probability threshold")
ax.set_ylabel("net gain ($, test set)")
savefig("06_profit_curve.png")

print(f"Best threshold: {best['threshold']:.2f} -> contact {int(best['customers_contacted'])} customers "
      f"out of {len(y_test)}, reach {int(best['churners_reached'])} of {int(y_test.sum())} churners, "
      f"net gain ${best['net_gain']:,.0f} on the test set (~20% of the customer base).")

# %% [markdown]
# ## 6. Recommendations
#
# 1. **Move month-to-month customers to annual contracts** (e.g. discount on a 12-month commitment):
#    contract type is the strongest controllable churn driver.
# 2. **Onboarding programme for the first 6 months**: welcome call, check of service quality, early
#    loyalty offer – this is when half of the churn happens.
# 3. **Push automatic payment** instead of electronic check (lower friction, lower churn).
# 4. **Bundle tech support / online security** for fiber customers, the most at-risk group.
# 5. **Score customers every month** with the model and contact those above the profit-maximising
#    threshold, starting with the *New high-spend* segment.
#
# *Limits: public sample dataset (one snapshot, no history of interactions); campaign assumptions
# must be calibrated with real offer costs and an A/B test.*
