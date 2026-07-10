"""
loading.py
==========
Robust ingestion of the raw meter CSVs.

Loading is treated as a *distinct, defensive* stage: we never assume the file
is clean. Concretely we defend against:
    * a UTF-8 BOM in front of the header (the files start with \\ufeff),
    * text / blank cells inside numeric columns (coerced to NaN, not crash),
    * unsorted or duplicated timestamps,
    * an unknown/irregular native sampling interval.

Each loader returns a tidy, time-indexed, all-numeric DataFrame plus a small
`LoadInfo` record describing what was found. Reporting stages consume the
LoadInfo objects, so the "what did the raw file look like" evidence is captured
exactly once, at the point of ingestion.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


@dataclass
class LoadInfo:
    """Provenance / first-look diagnostics for one raw measurement file."""
    key: str
    filename: str
    n_rows: int
    n_channels: int
    t_start: pd.Timestamp
    t_end: pd.Timestamp
    detected_interval_s: float
    n_duplicate_timestamps: int
    n_unsorted: int                 # rows that were out of chronological order
    non_numeric_cells: int          # cells coerced to NaN because they weren't numbers


def detect_interval_seconds(index: pd.DatetimeIndex) -> float:
    """Return the *robust* (median) sampling interval of a time index.

    Median, not mean: a handful of large gaps (logger reboot) would drag the
    mean upward and give a misleading "average" interval, whereas the median
    reports the interval that actually dominates the file.
    """
    if len(index) < 2:
        return float("nan")
    deltas = np.diff(index.values).astype("timedelta64[s]").astype(float)
    return float(np.median(deltas))


def load_measurement(key: str) -> tuple[pd.DataFrame, LoadInfo]:
    """Load one measurement file into a clean, time-indexed numeric frame."""
    meas = config.MEASUREMENTS[key]
    path = config.RAW_DIR / meas.filename

    # encoding='utf-8-sig' silently strips a leading BOM if present.
    raw = pd.read_csv(path, encoding="utf-8-sig")

    if config.TIME_COL not in raw.columns:
        raise ValueError(f"{meas.filename}: missing '{config.TIME_COL}' column")

    # Parse timestamps explicitly; unparseable -> NaT (surfaced, never guessed).
    ts = pd.to_datetime(raw[config.TIME_COL], errors="coerce")
    data = raw.drop(columns=[config.TIME_COL])

    # Coerce every data column to float. Count how many non-empty cells were
    # NOT valid numbers, because that is a genuine data-quality signal distinct
    # from an ordinary blank/missing cell.
    non_numeric = 0
    clean = {}
    for col in data.columns:
        coerced = pd.to_numeric(data[col], errors="coerce")
        original_nonblank = data[col].notna() & (data[col].astype(str).str.strip() != "")
        became_nan = coerced.isna() & original_nonblank
        non_numeric += int(became_nan.sum())
        clean[col] = coerced
    df = pd.DataFrame(clean)
    df.insert(0, config.TIME_COL, ts)

    # Drop rows with an unparseable timestamp – we cannot place them in time.
    df = df.dropna(subset=[config.TIME_COL])

    # Detect (before sorting) how many rows arrived out of order, then sort.
    unsorted = int((df[config.TIME_COL].diff().dt.total_seconds() < 0).sum())
    df = df.sort_values(config.TIME_COL, kind="stable")

    # Count duplicate timestamps but DO NOT silently drop them here; the
    # validation stage decides the policy. We only de-duplicate for indexing
    # by keeping the last reading of any exact-duplicate timestamp.
    dup_count = int(df[config.TIME_COL].duplicated().sum())
    df = df.drop_duplicates(subset=[config.TIME_COL], keep="last")

    df = df.set_index(config.TIME_COL)
    df.index.name = "timestamp"

    info = LoadInfo(
        key=key,
        filename=meas.filename,
        n_rows=len(df),
        n_channels=df.shape[1],
        t_start=df.index.min(),
        t_end=df.index.max(),
        detected_interval_s=detect_interval_seconds(df.index),
        n_duplicate_timestamps=dup_count,
        n_unsorted=unsorted,
        non_numeric_cells=non_numeric,
    )
    return df, info


def load_all() -> tuple[dict[str, pd.DataFrame], dict[str, LoadInfo]]:
    """Load every configured measurement. Returns (frames, infos) keyed by code."""
    frames, infos = {}, {}
    for key in config.MEASUREMENTS:
        frames[key], infos[key] = load_measurement(key)
    return frames, infos
