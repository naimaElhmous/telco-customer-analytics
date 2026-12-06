import pandas as pd
import pytest

from src.data import clean, load_raw
from src.features import add_features
from src.model import RetentionAssumptions, profit_curve
from src.segmentation import segment


@pytest.fixture(scope="module")
def df():
    return add_features(clean(load_raw()))


def test_total_charges_is_numeric_without_nulls(df):
    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 0


def test_new_customers_have_zero_total_charges(df):
    assert (df.loc[df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_customer_ids_are_unique(df):
    assert df["customerID"].is_unique


def test_churn_is_boolean_with_expected_rate(df):
    assert df["Churn"].dtype == bool
    assert 0.25 < df["Churn"].mean() < 0.28


def test_service_count_is_in_range(df):
    assert df["n_services"].between(0, 8).all()


def test_every_customer_gets_one_of_four_segments(df):
    seg = segment(df, k=4)
    assert seg["segment"].notna().all()
    assert seg["segment"].nunique() == 4


def test_profit_curve_contacting_nobody_costs_nothing():
    curve = profit_curve([1, 0, 1], [0.1, 0.2, 0.3], [50, 60, 70], RetentionAssumptions())
    assert curve.loc[curve["threshold"] == 0.95, "net_gain"].item() == 0


def test_profit_curve_math():
    a = RetentionAssumptions(offer_cost=10, success_rate=0.5, months_saved=12)
    curve = profit_curve([1, 0], [0.9, 0.9], [100, 100], a)
    # contact 2 customers (cost 20), save 0.5 x 12 x 100 = 600 from the churner
    assert curve.loc[curve["threshold"] == 0.5, "net_gain"].item() == 580
