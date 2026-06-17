"""Data layer for the power-structuring toolkit.

Two sources, same schema (a tidy hourly frame: power $/MWh, gas $/MMBtu, plus a
wind and a solar generation factor in [0, 1]):

1. `load_lseg(...)` reads the CSVs produced by `scripts/pull_power_data.py`
   (Henry Hub gas + a U.S. ISO power hub from LSEG). Real, proprietary — gitignored.
2. `synthetic_hourly(...)` builds a documented, fully reproducible ILLUSTRATIVE
   dataset so the repo runs end-to-end without any market-data entitlement. It is
   NOT market data; it reproduces the *structural* features the analytics exploit:
   seasonal + diurnal power shape, a midday "duck-curve" depression from solar, an
   anti-correlated wind profile, and mean-reverting gas.

The analytics in `spark.py` / `capture.py` are source-agnostic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 8760


def synthetic_hourly(start: str = "2023-01-01", years: int = 2, seed: int = 7) -> pd.DataFrame:
    """Reproducible illustrative hourly power/gas/renewable frame (NOT market data)."""
    rng = np.random.default_rng(seed)
    n = years * HOURS_PER_YEAR
    idx = pd.date_range(start, periods=n, freq="h")
    hour = idx.hour.to_numpy()
    doy = idx.dayofyear.to_numpy()
    is_weekend = np.asarray(idx.dayofweek >= 5)

    # --- gas: mean-reverting around a winter-peaking seasonal level ($/MMBtu) ---
    gas_season = 3.0 + 0.8 * np.cos(2 * np.pi * (doy - 15) / 365.25)  # winter high
    g = np.empty(n)
    g[0] = gas_season[0]
    shock = rng.normal(0, 0.04, n)
    for t in range(1, n):
        g[t] = g[t - 1] + 0.03 * (gas_season[t] - g[t - 1]) + shock[t]
    gas = np.clip(g, 1.2, None)

    # --- solar factor: midday bell, stronger in summer, zero at night ---
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0, None)
    summer = 0.6 + 0.4 * np.cos(2 * np.pi * (doy - 172) / 365.25)  # peak ~ Jun 21
    solar = np.clip(daylight * summer * (1 + rng.normal(0, 0.15, n)), 0, 1)

    # --- wind factor: higher at night / winter, broad noise, anti-solar ---
    wind_base = 0.35 + 0.15 * np.cos(2 * np.pi * (doy - 15) / 365.25) - 0.10 * daylight
    wind = np.clip(wind_base + rng.normal(0, 0.18, n), 0.02, 1)

    # --- power: load shape (diurnal + seasonal) minus a solar push (duck curve) ---
    diurnal = 1.0 + 0.45 * np.sin(np.pi * (hour - 5) / 14.0).clip(0)  # daytime ramp
    evening = 0.35 * np.exp(-((hour - 19.0) ** 2) / 4.0)              # evening peak
    seasonal = 1.0 + 0.20 * np.cos(2 * np.pi * (doy - 15) / 365.25) \
        + 0.25 * np.cos(2 * np.pi * (doy - 200) / 365.25)            # winter + summer humps
    load = (diurnal + evening) * seasonal * np.where(is_weekend, 0.92, 1.0)
    heat_rate_implied = 8.0  # links power to gas so the spark spread is realistic
    power = (heat_rate_implied * gas * load
             - 9.0 * solar                       # solar depresses midday prices
             + rng.normal(0, 4.0, n))
    # occasional scarcity spikes (ERCOT-style), a few percent of hours
    spike = rng.random(n) < 0.004
    power = power + spike * rng.uniform(80, 400, n)
    power = np.clip(power, 2.0, None)

    return pd.DataFrame(
        {"power": power, "gas": gas, "wind": wind, "solar": solar}, index=idx
    ).rename_axis("timestamp")


def is_peak(index: pd.DatetimeIndex) -> pd.Series:
    """U.S. on-peak convention: HE 7-22 (07:00-22:59), Mon-Fri (NERC-style, holidays ignored)."""
    h = index.hour
    wd = index.dayofweek < 5
    return pd.Series((h >= 7) & (h <= 22) & wd, index=index, name="is_peak")


def load_lseg(data_dir: str = "data") -> pd.DataFrame:
    """Load real LSEG power+gas frame written by scripts/pull_power_data.py."""
    from pathlib import Path

    p = Path(data_dir) / "power" / "hourly.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found - run scripts/pull_power_data.py first (LSEG session), "
            "or use synthetic_hourly() for an illustrative run.")
    return pd.read_csv(p, index_col=0, parse_dates=True)
