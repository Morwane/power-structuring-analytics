"""Unit tests for the power-structuring analytics."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import pytest

from src.capture import capture_rate, ppa_value
from src.data import is_peak, synthetic_hourly
from src.spark import spark_spread, tolling_option_kirk


def test_spark_spread_definition():
    assert spark_spread(50.0, 4.0, heat_rate=8.0, var_cost=2.0) == pytest.approx(50 - 32 - 2)


def test_synthetic_is_reproducible_and_clean():
    a, b = synthetic_hourly(seed=1), synthetic_hourly(seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert (a["power"] > 0).all() and (a["gas"] > 0).all()
    rn = a[["wind", "solar"]]
    assert ((rn >= 0) & (rn <= 1)).all().all()


def test_solar_captures_below_baseload():
    """Duck curve: solar generation should capture below the baseload average."""
    df = synthetic_hourly(years=2, seed=3)
    cr = capture_rate(df["power"], df["solar"])
    assert cr["capture_rate"] < 1.0          # solar is penalised
    assert cr["capture_price"] < cr["baseload"]


def test_wind_captures_higher_than_solar():
    df = synthetic_hourly(years=2, seed=3)
    solar = capture_rate(df["power"], df["solar"])["capture_rate"]
    wind = capture_rate(df["power"], df["wind"])["capture_rate"]
    assert wind > solar


def test_ppa_breakeven_zeroes_pnl():
    df = synthetic_hourly(years=1, seed=5)
    cap = capture_rate(df["power"], df["solar"])["capture_price"]
    ppa = ppa_value(df["power"], df["solar"], strike=cap, side="buyer")
    assert ppa["net_per_mwh"] == pytest.approx(0.0, abs=1e-9)


def test_tolling_option_nonnegative_and_above_intrinsic():
    intrinsic = max(45 - 8 * 3.5 - 3, 0.0)
    opt = tolling_option_kirk(45, 3.5, heat_rate=8.0, var_cost=3.0,
                              vol_power=0.5, vol_gas=0.4, rho=0.4, T=0.5)
    assert opt["value"] >= intrinsic - 1e-9   # time value is non-negative
    assert opt["value"] > 0


def test_tolling_option_increases_with_vol():
    base = tolling_option_kirk(40, 4.0, 8.0, 3.0, 0.3, 0.3, 0.3, 0.5)["value"]
    high = tolling_option_kirk(40, 4.0, 8.0, 3.0, 0.6, 0.3, 0.3, 0.5)["value"]
    assert high > base


def test_is_peak_convention():
    idx = pd.date_range("2024-01-01", periods=48, freq="h")  # Mon-Tue
    pk = is_peak(idx)
    assert pk.iloc[10]            # Monday HE 10 -> peak
    assert not pk.iloc[3]         # Monday 03:00 -> off-peak
