"""Renewable capture rate and PPA valuation.

A renewable asset does NOT earn the average power price: it only earns the price
*when it is generating*. Solar produces midday, exactly when solar floods the grid
and depresses prices (the "duck curve"), so it captures **below** the baseload
average. Wind is less penalised. The **capture rate** quantifies this:

    capture_price = sum(price_t * gen_t) / sum(gen_t)      (generation-weighted)
    capture_rate  = capture_price / mean(price)            (vs simple baseload avg)

This is the single most important number when pricing a renewable **PPA** (Power
Purchase Agreement): a buyer paying a fixed strike for the asset's output is long
the captured revenue and short the strike, so PPA value hinges on the capture rate,
not the headline forward price.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def capture_rate(price: pd.Series, generation: pd.Series) -> dict:
    """Generation-weighted capture price, baseload average, and the capture rate."""
    df = pd.concat([price.rename("p"), generation.rename("g")], axis=1).dropna()
    gsum = df["g"].sum()
    if gsum <= 0:
        return {"capture_price": np.nan, "baseload": float(df["p"].mean()), "capture_rate": np.nan}
    capture_price = float((df["p"] * df["g"]).sum() / gsum)
    baseload = float(df["p"].mean())
    return {
        "capture_price": capture_price,
        "baseload": baseload,
        "capture_rate": capture_price / baseload if baseload else np.nan,
    }


def capture_rate_by_year(price: pd.Series, generation: pd.Series) -> pd.DataFrame:
    """Capture rate per calendar year (PPAs are multi-year; the trend matters)."""
    out = {}
    for yr, idx in price.groupby(price.index.year).groups.items():
        out[yr] = capture_rate(price.loc[idx], generation.loc[idx])
    return pd.DataFrame(out).T


def ppa_value(price: pd.Series, generation: pd.Series, strike: float,
              side: str = "buyer") -> dict:
    """Mark a fixed-price (pay-as-produced) PPA against captured market revenue.

    A fixed-price PPA buyer pays `strike` $/MWh for every MWh produced and receives
    the market price. Net P&L per MWh produced = capture_price - strike (buyer).

    Returns net $/MWh, total $ over the sample, and the breakeven strike (= capture
    price, the fair fixed price that zeroes the contract).
    """
    cr = capture_rate(price, generation)
    gen_total = float(generation.reindex(price.index).fillna(0).sum())
    net_per_mwh = cr["capture_price"] - strike
    if side == "seller":
        net_per_mwh = -net_per_mwh
    return {
        "capture_price": cr["capture_price"],
        "capture_rate": cr["capture_rate"],
        "breakeven_strike": cr["capture_price"],
        "net_per_mwh": net_per_mwh,
        "net_total": net_per_mwh * gen_total,
        "mwh": gen_total,
    }
