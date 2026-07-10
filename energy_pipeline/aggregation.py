"""
aggregation.py
==============
Convert instantaneous power (a rate, in watts) into energy (a quantity, in
watt-hours) and build daily / weekly / monthly summary tables.

Key physical idea: a meter samples *power* P(t), but the bill is *energy*,
    E = integral of P dt.
With regular 20 s samples the integral becomes a Riemann sum:
    E[Wh] = sum( P_i * dt ) / 3600,   dt = 20 s.
We track a `coverage` fraction alongside every energy figure: if 30% of a day's
samples are missing, the raw sum under-reports energy by ~30%, so we report
both the measured energy and the coverage so nobody mistakes a data gap for an
efficiency win.

All summaries are computed from P on the fast grid, which is where energy lives.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _channel_power(master: pd.DataFrame) -> pd.DataFrame:
    """Extract just the '<ch> :: P' columns, renamed to bare channel names."""
    pcols = [c for c in master.columns if c.endswith(":: P")]
    p = master[pcols].copy()
    p.columns = [c.rsplit(" :: ", 1)[0] for c in pcols]
    return p


def summary_statistics(master: pd.DataFrame) -> pd.DataFrame:
    """Descriptive stats per (channel, measurement): count, mean, std, quantiles."""
    rows = []
    for col in master.columns:
        if col.endswith(":: PF"):
            continue
        ch, m = col.rsplit(" :: ", 1)
        s = master[col].dropna()
        if s.empty:
            continue
        tax = config.CHANNEL_BY_RAW.get(ch)
        rows.append({
            "store": tax.store if tax else "?",
            "category": tax.category if tax else "?",
            "device": tax.device if tax else ch,
            "raw_channel": ch,
            "measurement": m,
            "unit": config.MEASUREMENTS[m].unit,
            "count": int(s.size),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "p05": round(float(s.quantile(0.05)), 2),
            "median": round(float(s.median()), 2),
            "p95": round(float(s.quantile(0.95)), 2),
            "max": round(float(s.max()), 2),
        })
    return pd.DataFrame(rows)


def energy_by_period(master: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Energy (Wh) per channel per calendar period + data coverage per period.

    freq: pandas offset alias — 'D' (day), 'W' (week), 'ME' (month-end).
    Returns a long table: period, channel, energy_wh, coverage_pct.
    """
    p = _channel_power(master)
    dt_h = config.EXPECTED_INTERVAL_S / 3600.0  # hours per sample

    # Energy contribution of each sample = P * dt (Wh). NaN -> 0 energy but
    # counted as missing coverage.
    contrib = p * dt_h
    grouper = pd.Grouper(freq=freq)

    energy = contrib.groupby(grouper).sum(min_count=1)          # Wh per period
    present = p.notna().groupby(grouper).sum()                  # samples present
    total = p.groupby(grouper).size()                           # samples possible
    coverage = present.div(total, axis=0) * 100

    e_long = energy.stack().rename("energy_wh").reset_index()
    e_long.columns = ["period", "raw_channel", "energy_wh"]
    c_long = coverage.stack().rename("coverage_pct").reset_index()
    c_long.columns = ["period", "raw_channel", "coverage_pct"]

    out = e_long.merge(c_long, on=["period", "raw_channel"], how="left")
    out["energy_kwh"] = out["energy_wh"] / 1000.0
    out["coverage_pct"] = out["coverage_pct"].round(1)

    tax = pd.DataFrame(
        [(c.raw, c.store, c.category, c.device) for c in config.CHANNELS],
        columns=["raw_channel", "store", "category", "device"],
    )
    out = out.merge(tax, on="raw_channel", how="left")
    return out[["period", "store", "category", "device", "raw_channel",
                "energy_kwh", "coverage_pct"]]


def category_energy_pivot(daily_energy: pd.DataFrame) -> pd.DataFrame:
    """Daily kWh pivoted store x category (excludes Mains to avoid double count).

    Mains meters the WHOLE store, so summing Mains with sub-loads would
    double-count. We keep sub-load categories here and report Mains separately.
    """
    sub = daily_energy[daily_energy["category"] != config.CAT_MAINS]
    pivot = sub.pivot_table(index="period", columns=["store", "category"],
                            values="energy_kwh", aggfunc="sum")
    return pivot


def mains_vs_subload_reconciliation(daily_energy: pd.DataFrame) -> pd.DataFrame:
    """Per store/day: Mains energy vs summed sub-load energy.

    Physically, sum(sub-loads) <= Mains (Mains carries everything plus loads
    that may be unmetered). A sub-load total EXCEEDING Mains signals a scaling
    or labeling error. The 'metered_fraction' shows how much of each store's
    consumption the sub-meters actually explain.
    """
    mains = (daily_energy[daily_energy.category == config.CAT_MAINS]
             .groupby(["period", "store"])["energy_kwh"].sum()
             .rename("mains_kwh"))
    sub = (daily_energy[daily_energy.category != config.CAT_MAINS]
           .groupby(["period", "store"])["energy_kwh"].sum()
           .rename("subload_kwh"))
    rec = pd.concat([mains, sub], axis=1).reset_index()
    rec["metered_fraction_pct"] = (100 * rec["subload_kwh"] /
                                   rec["mains_kwh"].replace(0, np.nan)).round(1)
    rec["exceeds_mains"] = rec["subload_kwh"] > rec["mains_kwh"]
    return rec


def load_duration_table(master: pd.DataFrame, channel_raw: str) -> pd.DataFrame:
    """Load-duration curve data for one channel: power sorted descending vs
    the fraction of time that power is met or exceeded. A standard tool for
    seeing base load vs peaks."""
    col = f"{channel_raw} :: P"
    s = master[col].dropna().sort_values(ascending=False).reset_index(drop=True)
    if s.empty:
        return pd.DataFrame(columns=["exceedance_pct", "power_w"])
    return pd.DataFrame({
        "exceedance_pct": 100 * (np.arange(1, len(s) + 1) / len(s)),
        "power_w": s.values,
    })
