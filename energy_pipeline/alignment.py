"""
alignment.py
============
Turn five separately-sampled files into ONE rectangular master DataFrame on a
single, regular time grid.

The central problem discovered during profiling: P, S, I are logged every 20 s
but Q, V are logged every 120 s. You therefore cannot `concat`/`join` them
blindly — timestamps only line up once every six samples.

Strategy (documented because the choice matters):
  1. Build a canonical, perfectly-regular 20 s DatetimeIndex spanning the data.
     Reindexing onto it makes every real gap show up as an explicit NaN row,
     which is exactly what the auditor wants to see.
  2. Reindex the fast measurements (P, S, I) onto that grid with an EXACT
     match. No interpolation — a missing fast sample stays missing (honest).
  3. Reindex the slow measurements (Q, V) with nearest-neighbour within a
     tolerance (default 60 s). This "holds" each 2-minute reading across the
     six 20 s slots it represents. We accept that Q/V are lower native
     resolution and label them so; we never pretend they are 20 s data.

Output layout: a wide frame with columns named "<raw_channel> :: <MEAS>", e.g.
"C_Mains :: P". Flat strings (not a MultiIndex) so the Master CSV round-trips
cleanly through any tool. A long/tidy version is also provided for plotting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .config import THRESHOLDS as TH


def build_canonical_index(frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """A regular EXPECTED_INTERVAL_S grid covering the union of all files."""
    start = min(df.index.min() for df in frames.values())
    end = max(df.index.max() for df in frames.values())
    # Snap start down to a whole interval so ticks are deterministic.
    freq = f"{config.EXPECTED_INTERVAL_S}s"
    start = start.floor(freq)
    return pd.date_range(start=start, end=end, freq=freq)


def align_to_grid(
    frames: dict[str, pd.DataFrame],
    grid: pd.DatetimeIndex,
) -> dict[str, pd.DataFrame]:
    """Reindex each measurement onto the canonical grid per its native class."""
    out = {}
    tol = pd.Timedelta(seconds=TH.align_tolerance_s)
    for key, df in frames.items():
        if key in config.SECONDARY_KEYS:
            # slow grid -> nearest within tolerance (step-hold the 2-min value)
            out[key] = df.reindex(grid, method="nearest", tolerance=tol)
        else:
            # fast grid -> exact match; unmatched ticks become NaN (real gaps)
            out[key] = df.reindex(grid)
        out[key].index.name = "timestamp"
    return out


def build_master_wide(aligned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Assemble the wide master: columns '<raw_channel> :: <MEAS>'."""
    pieces = []
    for key, df in aligned.items():
        renamed = df.rename(columns={c: f"{c} :: {key}" for c in df.columns})
        pieces.append(renamed)
    master = pd.concat(pieces, axis=1)
    # Deterministic column order: group by channel, then P,S,Q,I,V.
    meas_order = {k: i for i, k in enumerate(("P", "S", "Q", "I", "V"))}
    def sort_key(col):
        ch, m = col.rsplit(" :: ", 1)
        return (ch, meas_order.get(m, 99))
    master = master[sorted(master.columns, key=sort_key)]
    master.index.name = "timestamp"
    return master


def add_derived_columns(master: pd.DataFrame) -> pd.DataFrame:
    """Append engineering-derived series that auditors reason about directly.

        Power factor  PF = P / S               (dimensionless, sign = direction)
    Computed per channel wherever both P and S exist. PF condenses the power
    triangle into one number: 1.0 = purely resistive/efficient, low = lots of
    reactive current the utility still bills you to move.
    """
    channels = sorted({c.rsplit(" :: ", 1)[0] for c in master.columns})
    for ch in channels:
        pcol, scol = f"{ch} :: P", f"{ch} :: S"
        if pcol in master.columns and scol in master.columns:
            pf = master[pcol] / master[scol].replace(0, np.nan)
            master[f"{ch} :: PF"] = pf.clip(-1.5, 1.5)  # clip absurd division noise
    return master


def to_long(master: pd.DataFrame) -> pd.DataFrame:
    """Tidy/long form: one row per (timestamp, channel, measurement, value).

    Long form is what most plotting / group-by code wants. We also join the
    taxonomy so every row carries store/category/device for easy roll-ups.
    """
    base_cols = [c for c in master.columns if not c.endswith(":: PF")]
    long = master[base_cols].stack().rename("value").reset_index()
    long.columns = ["timestamp", "channel_measure", "value"]
    parts = long["channel_measure"].str.rsplit(" :: ", n=1, expand=True)
    long["raw_channel"] = parts[0]
    long["measurement"] = parts[1]
    long = long.drop(columns=["channel_measure"])

    tax = pd.DataFrame(
        [(c.raw, c.store, c.category, c.device, c.is_mixed) for c in config.CHANNELS],
        columns=["raw_channel", "store", "category", "device", "is_mixed"],
    )
    long = long.merge(tax, on="raw_channel", how="left")
    return long
