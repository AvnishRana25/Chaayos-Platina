"""
reporting.py
============
Materialisation layer: turn in-memory report DataFrames into files on disk, and
build the static equipment-metadata table and the load-provenance record.

Nothing here computes analytics; it only formats and writes. Keeping I/O in one
module means the analytic functions stay pure and testable.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .loading import LoadInfo


def equipment_metadata() -> pd.DataFrame:
    """The static asset register derived from the taxonomy in config."""
    rows = [{
        "raw_channel": c.raw,
        "store": c.store,
        "category": c.category,
        "device": c.device,
        "is_mixed_channel": c.is_mixed,
    } for c in config.CHANNELS]
    df = pd.DataFrame(rows)
    return df.sort_values(["store", "category", "device"]).reset_index(drop=True)


def load_provenance(infos: dict[str, LoadInfo]) -> pd.DataFrame:
    """One row per source file capturing exactly what ingestion found."""
    rows = []
    for key, i in infos.items():
        rows.append({
            "measurement": key,
            "file": i.filename,
            "unit": config.MEASUREMENTS[key].unit,
            "rows": i.n_rows,
            "channels": i.n_channels,
            "t_start": i.t_start,
            "t_end": i.t_end,
            "native_interval_s": round(i.detected_interval_s, 1),
            "duplicate_timestamps": i.n_duplicate_timestamps,
            "unsorted_rows": i.n_unsorted,
            "non_numeric_cells_coerced": i.non_numeric_cells,
        })
    return pd.DataFrame(rows)


def write_csv(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    df.to_csv(path, index=index)
    return path
