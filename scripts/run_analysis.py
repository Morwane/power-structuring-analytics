"""End-to-end power-structuring analysis (runs out-of-the-box on illustrative data).

    python scripts/run_analysis.py            # illustrative synthetic data
    python scripts/run_analysis.py --lseg      # real LSEG data (after pull_power_data.py)

Produces: spark-spread stats, a renewable capture-rate table (solar vs wind), a PPA
mark, a tolling-strip valuation, a gas/power scenario grid, and a figure.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from src.capture import capture_rate_by_year, ppa_value
from src.curve import peak_offpeak_means, scenario_grid, shape_profile
from src.data import load_lseg, synthetic_hourly
from src.spark import implied_heat_rate, spark_spread, tolling_strip_value

HEAT_RATE, VAR_COST = 8.0, 3.0   # 8 MMBtu/MWh CCGT, $3/MWh VO&M


def main(use_lseg: bool):
    df = load_lseg() if use_lseg else synthetic_hourly()
    src_label = "LSEG (real)" if use_lseg else "ILLUSTRATIVE synthetic (not market data)"
    out = [f"Data source: {src_label}", f"Sample: {df.index.min()} -> {df.index.max()} "
           f"({len(df):,} hours)\n"]

    # 1. spark spread & implied heat rate
    spark = spark_spread(df["power"], df["gas"], HEAT_RATE, VAR_COST)
    ihr = implied_heat_rate(df["power"], df["gas"])
    pk = peak_offpeak_means(df["power"])
    out += ["=== Spark spread (8 MMBtu/MWh CCGT) ===",
            f"  mean {spark.mean():+.2f} $/MWh | hours in-the-money {100*(spark>0).mean():.1f}%",
            f"  market-implied heat rate: mean {ihr.mean():.1f} MMBtu/MWh",
            f"  power peak {pk['peak']:.1f} / off-peak {pk['offpeak']:.1f} $/MWh "
            f"(ratio {pk['peak_ratio']:.2f})\n"]

    # 2. renewable capture rates: solar vs wind
    out.append("=== Renewable capture rate (vs baseload average) ===")
    cr_by_tech = {}
    for tech in ("solar", "wind"):
        cr = capture_rate_by_year(df["power"], df[tech])
        cr_by_tech[tech] = cr
        avg = cr["capture_rate"].mean()
        out.append(f"  {tech:5}: capture rate {100*avg:.1f}%  "
                   f"(capture ${cr['capture_price'].mean():.1f} vs baseload ${cr['baseload'].mean():.1f})")
    out.append("  -> solar captures below baseload (duck curve); wind closer to 100%.\n")

    # 3. PPA mark (solar, fixed $/MWh strike)
    solar_cr = capture_rate_by_year(df["power"], df["solar"])["capture_price"].mean()
    strike = round(solar_cr * 0.95, 1)   # buyer signs ~5% below capture -> positive carry
    ppa = ppa_value(df["power"], df["solar"], strike, side="buyer")
    out += ["=== Solar PPA (buyer, pay-as-produced) ===",
            f"  strike ${strike}/MWh | capture ${ppa['capture_price']:.1f} | "
            f"breakeven ${ppa['breakeven_strike']:.1f}",
            f"  net {ppa['net_per_mwh']:+.2f} $/MWh over {ppa['mwh']:,.0f} MWh "
            f"= ${ppa['net_total']:,.0f}\n"]

    # 4. tolling strip (12 monthly spark-spread options) on a flat forward
    F_power, F_gas = float(df["power"].mean()), float(df["gas"].mean())
    months = pd.period_range("2026-01", periods=12, freq="M")
    fwd = pd.DataFrame({"F_power": F_power, "F_gas": F_gas,
                        "T": [(i + 1) / 12 for i in range(12)]},
                       index=months.astype(str))
    # forward vols from DAILY average prices (hourly spot is too spiky for a month-ahead
    # forward option); annualise by sqrt(252) and cap power vol at a desk-plausible level.
    daily = df[["power", "gas"]].resample("D").mean().dropna()
    dret = np.log(daily).diff().dropna()
    vol_p = min(float(dret["power"].std() * np.sqrt(252)), 0.80)
    vol_g = float(dret["gas"].std() * np.sqrt(252))
    rho = float(dret["power"].corr(dret["gas"]))
    strip = tolling_strip_value(fwd, HEAT_RATE, VAR_COST, vol_p, vol_g, rho,
                                hours_per_period=730)
    out += ["=== Tolling agreement (strip of 12 monthly spark-spread calls, Kirk) ===",
            f"  vols power {vol_p:.0%} / gas {vol_g:.0%} | rho {rho:+.2f}",
            f"  total optionality {strip['value_per_mwh'].sum():.2f} $/MWh "
            f"= ${strip['value_per_mw'].sum():,.0f} per MW of capacity\n"]

    # 5. scenario grid
    out.append("=== Spark-spread scenario grid ($/MWh) ===")
    grid = scenario_grid(F_power, F_gas, HEAT_RATE, VAR_COST)
    out.append(grid.round(1).to_string())

    report = "\n".join(out)
    (REPO / "reports").mkdir(exist_ok=True)
    (REPO / "reports" / "analysis.txt").write_text(report)
    print(report)
    _figures(df, spark, cr_by_tech, strip, grid, src_label)


def _figures(df, spark, cr_by_tech, strip, grid, src_label):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return
    assets = REPO / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: duck-curve shape + spark-spread distribution ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    hourly = df.groupby(df.index.hour)[["power", "solar", "wind"]].mean()
    pwr = hourly["power"] / hourly["power"].mean()
    ax[0].plot(hourly.index, pwr, "k-", lw=2, label="power (norm.)")
    ax[0].plot(hourly.index, hourly["solar"], "C1-", label="solar factor")
    ax[0].plot(hourly.index, hourly["wind"], "C0-", label="wind factor")
    ax[0].set_title("Average daily shape - the duck curve"); ax[0].set_xlabel("hour of day")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    ax[1].hist(spark.clip(-20, 60), bins=60, color="C2", alpha=0.8)
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set_title("Spark-spread distribution ($/MWh)"); ax[1].set_xlabel("$/MWh")
    ax[1].grid(alpha=0.3)
    fig.suptitle(f"Power structuring analytics - {src_label}", fontsize=10)
    fig.tight_layout(); fig.savefig(assets / "power_analytics.png", dpi=300); plt.close(fig)

    # --- Fig 2: renewable capture rate by year (solar vs wind) ---
    fig, ax = plt.subplots(figsize=(7, 4))
    yrs = cr_by_tech["solar"].index.astype(str)
    x = np.arange(len(yrs))
    ax.bar(x - 0.2, 100 * cr_by_tech["solar"]["capture_rate"], 0.4, label="solar", color="C1")
    ax.bar(x + 0.2, 100 * cr_by_tech["wind"]["capture_rate"], 0.4, label="wind", color="C0")
    ax.axhline(100, color="k", ls="--", lw=1, label="baseload (100%)")
    ax.set_xticks(x); ax.set_xticklabels(yrs); ax.set_ylabel("capture rate (%)")
    ax.set_title("Renewable capture rate vs baseload"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(assets / "capture_rate.png", dpi=300); plt.close(fig)

    # --- Fig 3: tolling strip value by month ---
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(strip)), strip["value_per_mwh"], color="C3", alpha=0.85)
    ax.set_xticks(range(len(strip))); ax.set_xticklabels(strip.index, rotation=45, fontsize=7, ha="right")
    ax.set_ylabel("option value ($/MWh)")
    ax.set_title("Tolling agreement - monthly spark-spread option value (Kirk)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(assets / "tolling_strip.png", dpi=300); plt.close(fig)

    # --- Fig 4: spark-spread scenario heatmap (gas x power) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(grid.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(grid.shape[1])); ax.set_xticklabels(grid.columns, fontsize=8)
    ax.set_yticks(range(grid.shape[0])); ax.set_yticklabels(grid.index, fontsize=8)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title("Spark-spread scenario grid ($/MWh)"); fig.colorbar(im, label="$/MWh")
    fig.tight_layout(); fig.savefig(assets / "scenario_grid.png", dpi=300); plt.close(fig)

    print("\nFigures: power_analytics.png, capture_rate.png, tolling_strip.png, scenario_grid.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lseg", action="store_true", help="use real LSEG data")
    main(ap.parse_args().lseg)
