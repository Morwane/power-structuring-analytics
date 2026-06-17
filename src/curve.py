"""Forward-curve shaping and scenario analysis for power.

Power is quoted as monthly peak / off-peak forward blocks, but assets and PPAs settle
hour-by-hour. Two desk tasks live here:

1. `shape_profile` — derive the hourly/peak shape from a historical hourly series so a
   monthly forward can be shaped down to an hourly delivery profile.
2. `scenario_grid` — stress a spark spread across gas-price and heat-rate (power/gas
   ratio) scenarios, the standard 2-D risk grid a structured-power desk runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import is_peak
from .spark import spark_spread


def peak_offpeak_means(price: pd.Series) -> dict:
    """Average on-peak vs off-peak price, and the peak/off-peak ratio."""
    pk = is_peak(price.index)
    on = float(price[pk].mean())
    off = float(price[~pk].mean())
    return {"peak": on, "offpeak": off, "peak_ratio": on / off if off else np.nan}


def shape_profile(price: pd.Series) -> pd.Series:
    """Average hourly shape factor (price_hour / daily_mean), indexed 0-23.

    Multiplying a monthly base forward by this profile shapes it to an hourly curve.
    """
    daily_mean = price.groupby(price.index.normalize()).transform("mean")
    factor = (price / daily_mean)
    return factor.groupby(factor.index.hour).mean().rename("shape_factor")


def scenario_grid(F_power: float, F_gas: float, heat_rate: float, var_cost: float,
                  gas_shifts=(-0.5, -0.25, 0.0, 0.25, 0.5),
                  power_shifts=(-0.2, -0.1, 0.0, 0.1, 0.2)) -> pd.DataFrame:
    """Spark spread ($/MWh) on a grid of relative gas and power price shocks."""
    rows = {}
    for ps in power_shifts:
        rows[f"power{ps:+.0%}"] = {
            f"gas{gs:+.0%}": spark_spread(F_power * (1 + ps), F_gas * (1 + gs),
                                          heat_rate, var_cost)
            for gs in gas_shifts
        }
    return pd.DataFrame(rows).T
