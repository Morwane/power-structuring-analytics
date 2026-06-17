"""Fetch real U.S. power + Henry Hub gas from LSEG (run with an active Workspace).

Audit-first: tries each candidate RIC, keeps what returns data, reports coverage.
Power hubs are entitlement-dependent; Henry Hub gas (NGc1) is the reliable anchor.
Edit POWER_RICS to the hub your entitlement covers (PJM West, ERCOT North, etc.).

    python scripts/pull_power_data.py
Output: data/power/hourly.csv  (gitignored - proprietary LSEG data)

NOTE: LSEG day-ahead power is typically daily/hourly settle, gas is daily. The script
aligns to a common daily frame and forward-fills gas onto the power calendar; replace
the resampling with true hourly ISO data if your entitlement provides it.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import pandas as pd

OUT = REPO / "data" / "power"
START, END = "2019-01-01", "2026-06-01"

# Candidate RICs — adjust to your entitlement. These are common forms; verify in Workspace.
GAS_RIC = "NGc1"                       # Henry Hub front-month ($/MMBtu)
POWER_RICS = ["PJMD-W.....", "ERCN-NTH", "MISO-IN"]  # placeholders: set to your hub


def main():
    import lseg.data as ld
    ld.open_session()
    log = []
    try:
        gas = _hist(ld, GAS_RIC, log)
        power = None
        for ric in POWER_RICS:
            power = _hist(ld, ric, log)
            if power is not None:
                power.name = "power"
                break
    finally:
        ld.close_session()

    print("=" * 60, "\nLSEG POWER+GAS FETCH\n", "=" * 60, sep="")
    for ric, status in log:
        print(f"  {ric:14} {status}")

    if power is None or gas is None:
        print("\nNo usable power+gas pair. Set POWER_RICS to an entitled hub, or "
              "run the analysis on illustrative data: python scripts/run_analysis.py")
        return

    df = pd.concat([power.rename("power"), gas.rename("gas")], axis=1).ffill().dropna()
    # capture profiles need a renewable generation series; if you have ISO wind/solar
    # generation RICs, add them here. Otherwise the synthetic profiles are used downstream.
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "hourly.csv")
    print(f"\nSaved {len(df):,} rows -> {OUT/'hourly.csv'}")


def _hist(ld, ric, log):
    try:
        d = ld.get_history(universe=ric, fields=["TRDPRC_1"], interval="daily",
                           start=START, end=END)
        if d is None or d.empty:
            log.append((ric, "EMPTY")); return None
        s = d.iloc[:, 0].dropna()
        s.index = pd.to_datetime(s.index)
        log.append((ric, f"OK {len(s)} obs {s.index.min().date()}->{s.index.max().date()}"))
        return s.sort_index()
    except Exception as e:
        log.append((ric, f"ERR {type(e).__name__}")); return None


if __name__ == "__main__":
    main()
