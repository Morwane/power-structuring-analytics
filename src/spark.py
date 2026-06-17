"""Spark spread and the tolling (spark-spread) option.

A gas-fired generator earns the **spark spread**: the power price it sells minus the
cost of the gas it burns to make 1 MWh,

    spark = power - heat_rate * gas - var_cost            ($/MWh)

where `heat_rate` is the plant's efficiency (MMBtu burned per MWh). Optionally net
emissions cost `carbon * ef` (irrelevant in U.S. ISOs today, used in EU/EPEX → "clean
spark spread").

A flexible plant only runs when the spark spread is positive, so its economics are a
**strip of daily call options on the spark spread** — a tolling agreement. Each option
is a *spread option* (two correlated underlyings: power and gas), priced here with
**Kirk's approximation** (the desk-standard closed form), so the toolkit values the
*optionality* of a flexible asset, not just the running margin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def spark_spread(power, gas, heat_rate: float = 8.0, var_cost: float = 3.0,
                 carbon: float = 0.0, emission_factor: float = 0.0):
    """Realised spark (or clean spark) spread in $/MWh, element-wise.

    heat_rate in MMBtu/MWh; var_cost in $/MWh (VO&M); carbon in $/tCO2;
    emission_factor in tCO2/MWh (carbon * emission_factor = carbon cost per MWh).
    """
    return power - heat_rate * gas - var_cost - carbon * emission_factor


def implied_heat_rate(power, gas):
    """Market-implied heat rate = power / gas (MMBtu/MWh). A core power-trading gauge."""
    return power / gas


def tolling_option_kirk(F_power: float, F_gas: float, heat_rate: float, var_cost: float,
                        vol_power: float, vol_gas: float, rho: float, T: float,
                        r: float = 0.0) -> dict:
    """Value one MWh of spark-spread call optionality via Kirk's approximation.

    Payoff at T: max(P - heat_rate*G - var_cost, 0). Treats S1 = F_power and
    S2 = heat_rate * F_gas as the two legs of a spread option, K = var_cost.

    Parameters
    ----------
    F_power, F_gas : forward power ($/MWh) and gas ($/MMBtu) for the delivery period.
    heat_rate : MMBtu/MWh.   var_cost : $/MWh (the spread strike).
    vol_power, vol_gas : annualised lognormal vols of the two legs.
    rho : power-gas correlation.   T : time to expiry (years).   r : discount rate.

    Returns dict with option value ($/MWh), the two leg forwards and the spread vol.
    """
    S1 = float(F_power)
    S2 = heat_rate * float(F_gas)
    Z = S2 + var_cost                      # Kirk's shifted second leg
    if Z <= 0 or S1 <= 0 or T <= 0:
        intrinsic = max(S1 - S2 - var_cost, 0.0)
        return {"value": intrinsic, "S1": S1, "S2": S2, "spread_vol": 0.0}
    w = S2 / Z
    sig = np.sqrt(vol_power**2 - 2 * rho * vol_power * vol_gas * w + (vol_gas * w) ** 2)
    sT = sig * np.sqrt(T)
    d1 = (np.log(S1 / Z) + 0.5 * sT**2) / sT
    d2 = d1 - sT
    value = np.exp(-r * T) * (S1 * norm.cdf(d1) - Z * norm.cdf(d2))
    return {"value": float(value), "S1": S1, "S2": S2, "spread_vol": float(sig)}


def tolling_strip_value(forwards: pd.DataFrame, heat_rate: float, var_cost: float,
                        vol_power: float, vol_gas: float, rho: float,
                        hours_per_period: float, r: float = 0.0) -> pd.DataFrame:
    """Value a strip of monthly spark-spread options (a tolling agreement).

    `forwards` indexed by delivery month with columns F_power, F_gas, T (years to
    expiry). Returns per-month option value ($/MWh) and capacity value ($ per MW).
    """
    rows = []
    for month, row in forwards.iterrows():
        opt = tolling_option_kirk(row["F_power"], row["F_gas"], heat_rate, var_cost,
                                  vol_power, vol_gas, rho, float(row["T"]), r)
        rows.append({
            "month": month,
            "value_per_mwh": opt["value"],
            "value_per_mw": opt["value"] * hours_per_period,
            "spread_vol": opt["spread_vol"],
        })
    return pd.DataFrame(rows).set_index("month")
