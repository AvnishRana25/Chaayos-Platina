"""
plotting.py
===========
Publication-quality figures. Every function saves a PNG and returns its path,
so the pipeline can assemble a gallery. We keep a single consistent visual
style (fonts, grid, dpi) so the whole report looks like one document.

Figures produced:
    1. mains_timeseries      - each store's Mains power over time
    2. missing_heatmap       - a data-availability matrix (channels x time)
    3. category_stack        - stacked area of sub-load categories (one store)
    4. daily_energy_bars     - kWh/day per store
    5. load_duration         - load-duration curve for a channel
    6. power_factor_hist     - PF distribution (exposes reversed-CT channels)
    7. changepoint           - ruptures regime segmentation of a Mains signal
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # headless / file-only backend
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt

from . import config

# ---- one house style for the whole report -------------------------------- #
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})
STORE_COLORS = {"A": "#1b6ca8", "B": "#e07b39", "C": "#2a9d59"}


def _save(fig, name: str) -> Path:
    path = config.PLOT_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def mains_timeseries(master: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5))
    for store in ("A", "B", "C"):
        col = f"{store}_Mains :: P"
        if col in master.columns:
            # Drive matplotlib directly (not Series.plot) so the datetime axis
            # uses mdates conversion, avoiding pandas' period-based converter.
            ax.plot(master.index, master[col] / 1000, lw=0.7,
                    color=STORE_COLORS[store], label=f"Store {store} Mains")
    ax.set_title("Main Feeder Real Power over Time")
    ax.set_ylabel("Active power (kW)")
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%d\n%H:%M"))
    ax.legend(loc="upper right", frameon=False)
    return _save(fig, "01_mains_timeseries.png")


def missing_heatmap(master: pd.DataFrame) -> Path:
    """Data-availability matrix. Rows = channels (P), columns = time bins,
    colour = fraction present. Instantly reveals grouped/gateway dropouts."""
    pcols = [c for c in master.columns if c.endswith(":: P")]
    p = master[pcols].copy()
    p.columns = [c.rsplit(" :: ", 1)[0] for c in pcols]
    # coarsen to hourly availability so the image is legible
    avail = p.notna().resample("1h").mean()
    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(avail.T.values, aspect="auto", cmap="RdYlGn",
                   vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(avail.columns)))
    ax.set_yticklabels(avail.columns, fontsize=7)
    xt = np.linspace(0, len(avail) - 1, 8).astype(int)
    ax.set_xticks(xt)
    ax.set_xticklabels([avail.index[i].strftime("%b-%d %H:%M") for i in xt],
                       rotation=30, ha="right", fontsize=8)
    ax.set_title("Data Availability (green = present, red = missing) — hourly")
    fig.colorbar(im, ax=ax, shrink=0.6, label="fraction of samples present")
    return _save(fig, "02_missing_heatmap.png")


def category_stack(master: pd.DataFrame, store: str) -> Path:
    """Stacked area of sub-load categories for one store (hourly mean kW)."""
    cats = {}
    for ch in config.CHANNELS:
        if ch.store != store or ch.category == config.CAT_MAINS:
            continue
        col = f"{ch.raw} :: P"
        if col in master.columns:
            cats.setdefault(ch.category, []).append(master[col])
    if not cats:
        fig, ax = plt.subplots(); return _save(fig, f"03_category_stack_{store}.png")
    series = {k: pd.concat(v, axis=1).sum(axis=1) / 1000 for k, v in cats.items()}
    df = pd.DataFrame(series).resample("1h").mean().clip(lower=0)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stackplot(df.index, [df[c] for c in df.columns], labels=df.columns, alpha=0.85)
    ax.set_title(f"Store {store}: Sub-load Composition (hourly mean)")
    ax.set_ylabel("Power (kW)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%d\n%H:%M"))
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    return _save(fig, f"03_category_stack_{store}.png")


def daily_energy_bars(daily_energy: pd.DataFrame) -> Path:
    mains = daily_energy[daily_energy.category == config.CAT_MAINS]
    pivot = mains.pivot_table(index="period", columns="store",
                              values="energy_kwh", aggfunc="sum")
    # Convert the datetime index to plain string labels so the bar chart uses a
    # categorical x-axis (no datetime<->period conversion).
    pivot.index = [p.strftime("%b-%d") for p in pivot.index]
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, color=[STORE_COLORS.get(c, "#888") for c in pivot.columns])
    ax.set_title("Daily Mains Energy per Store")
    ax.set_ylabel("Energy (kWh/day)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Store", frameon=False)
    return _save(fig, "04_daily_energy_bars.png")


def load_duration(ldc: pd.DataFrame, channel_raw: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ldc["exceedance_pct"], ldc["power_w"] / 1000, color="#333", lw=1.4)
    ax.fill_between(ldc["exceedance_pct"], ldc["power_w"] / 1000, alpha=0.15, color="#1b6ca8")
    ax.set_title(f"Load-Duration Curve — {channel_raw}")
    ax.set_xlabel("% of time load is met or exceeded")
    ax.set_ylabel("Power (kW)")
    return _save(fig, "05_load_duration.png")


def power_factor_hist(master: pd.DataFrame) -> Path:
    """Distribution of per-sample power factor across channels. A healthy
    load clusters near +1; mass at negative PF is the reversed-CT fingerprint."""
    pf_cols = [c for c in master.columns if c.endswith(":: PF")]
    vals = master[pf_cols].to_numpy().ravel()
    vals = vals[~np.isnan(vals)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(vals, bins=80, range=(-1.2, 1.2), color="#5a4fcf", alpha=0.85)
    ax.axvline(0, color="k", lw=1)
    ax.axvspan(-1.2, 0, color="red", alpha=0.06)
    ax.set_title("Power-Factor Distribution (red zone = negative PF ⇒ reversed CT)")
    ax.set_xlabel("Power factor  P/S")
    ax.set_ylabel("sample count")
    return _save(fig, "06_power_factor_hist.png")


def changepoint(master: pd.DataFrame, channel_raw: str, n_bkps: int = 6) -> Path:
    """Segment a Mains signal into operating regimes with ruptures (PELT/Dynp).

    We downsample to a manageable series, fill short gaps, then run the Dynp
    (dynamic programming) search with an L2 cost. Changepoints approximate the
    times the store transitions between operating states (closed / warm-up /
    peak service / wind-down). Purely descriptive — no recommendations."""
    col = f"{channel_raw} :: P"
    s = (master[col] / 1000).resample("5min").mean().interpolate(limit=6)
    s = s.dropna()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(s.index, s.values, color="#444", lw=0.9, label=channel_raw)
    if len(s) > n_bkps + 2:
        algo = rpt.Dynp(model="l2", min_size=6).fit(s.values.reshape(-1, 1))
        bkps = algo.predict(n_bkps=n_bkps)
        for b in bkps[:-1]:
            ax.axvline(s.index[b], color="crimson", ls="--", lw=1)
    ax.set_title(f"Operating-Regime Changepoints — {channel_raw} (5-min mean)")
    ax.set_ylabel("Power (kW)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%d\n%H:%M"))
    ax.legend(loc="upper right", frameon=False)
    return _save(fig, "07_changepoints.png")
