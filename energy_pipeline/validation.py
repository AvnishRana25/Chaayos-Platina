"""
validation.py
=============
The diagnostic heart of the pipeline. Every function here is *pure*: it takes
data in and returns a tidy report DataFrame out, with no side effects. That
makes each check independently testable and independently exportable as CSV.

The checks, and the real-world failure each one catches:

  timestamp_report   -> logger reboots, clock drift, gaps, duplicate rows
  missing_report     -> channel/gateway dropouts, sensors never wired
  negative_report    -> reversed CT clamps, sign-convention errors
  flatline_report    -> frozen sensors, saturated/stuck ADC, dead equipment
  outlier_report     -> spikes, glitches, impossible physical values
  physics_report     -> internal inconsistency between P, Q, S, V, I
  sensor_health      -> one-line verdict per channel, synthesised from above

We deliberately separate "statistically unusual" (outliers, via robust
median/MAD) from "physically impossible" (outside nameplate bounds). The
second is a much stronger claim and is reported on its own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .config import THRESHOLDS as TH


# --------------------------------------------------------------------------- #
# Timestamps
# --------------------------------------------------------------------------- #
def timestamp_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per measurement describing the time axis quality."""
    rows = []
    for key, df in frames.items():
        idx = df.index
        interval = config.MEASUREMENTS  # noqa (kept for clarity)
        expected = np.median(np.diff(idx.values).astype("timedelta64[s]").astype(float))
        deltas = pd.Series(np.diff(idx.values).astype("timedelta64[s]").astype(float))
        gap_mask = deltas > TH.gap_factor * expected
        # "missing samples" = how many regular ticks are absent inside the gaps
        missing_ticks = int(((deltas[gap_mask] / expected).round() - 1).sum())
        span = (idx.max() - idx.min()).total_seconds()
        ideal_rows = int(round(span / expected)) + 1
        rows.append({
            "measurement": key,
            "t_start": idx.min(),
            "t_end": idx.max(),
            "duration_hours": round(span / 3600, 2),
            "native_interval_s": round(expected, 1),
            "n_rows": len(df),
            "ideal_rows_if_regular": ideal_rows,
            "coverage_pct": round(100 * len(df) / ideal_rows, 2),
            "monotonic_increasing": bool(idx.is_monotonic_increasing),
            "n_gaps": int(gap_mask.sum()),
            "largest_gap_s": round(float(deltas.max()), 1),
            "missing_ticks_in_gaps": missing_ticks,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Missing data
# --------------------------------------------------------------------------- #
def missing_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per (measurement, channel) missing-value counts and fractions."""
    rows = []
    for key, df in frames.items():
        n = len(df)
        for col in df.columns:
            miss = int(df[col].isna().sum())
            rows.append({
                "measurement": key,
                "raw_channel": col,
                "n": n,
                "n_missing": miss,
                "missing_pct": round(100 * miss / n, 2) if n else np.nan,
                "all_missing": miss == n,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Negative readings
# --------------------------------------------------------------------------- #
def negative_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count negative readings per channel, respecting each measurement's sign rule."""
    rows = []
    for key, df in frames.items():
        negative_ok = config.MEASUREMENTS[key].negative_ok
        for col in df.columns:
            s = df[col]
            valid = s.notna().sum()
            neg = int((s < 0).sum())
            rows.append({
                "measurement": key,
                "raw_channel": col,
                "n_valid": int(valid),
                "n_negative": neg,
                "negative_pct": round(100 * neg / valid, 2) if valid else np.nan,
                "min_value": float(s.min()) if valid else np.nan,
                "negatives_expected": negative_ok,
                # flag only the *unexpected* negatives
                "flag": (not negative_ok) and valid > 0 and (neg / valid) > 0.01,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Flatlines (stuck sensors)
# --------------------------------------------------------------------------- #
def _longest_constant_run(s: pd.Series) -> int:
    """Longest run of consecutive *identical, non-NaN* values."""
    v = s.to_numpy()
    best = cur = 0
    prev = np.nan
    for x in v:
        if np.isnan(x):
            cur = 0
            prev = np.nan
            continue
        if x == prev:
            cur += 1
        else:
            cur = 1
            prev = x
        best = max(best, cur)
    return best


def flatline_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Detect frozen sensors: globally-constant channels and long stuck runs."""
    rows = []
    for key, df in frames.items():
        for col in df.columns:
            s = df[col].dropna()
            if s.empty:
                rows.append({"measurement": key, "raw_channel": col,
                             "n_valid": 0, "is_globally_flat": False,
                             "longest_flat_run": 0, "flat_run_minutes": 0.0,
                             "flag": False})
                continue
            longest = _longest_constant_run(df[col])
            interval = config.MEASUREMENTS  # unused, kept for symmetry
            native = np.median(np.diff(df.index.values).astype("timedelta64[s]").astype(float))
            rows.append({
                "measurement": key,
                "raw_channel": col,
                "n_valid": int(s.size),
                "is_globally_flat": bool(s.min() == s.max()),
                "longest_flat_run": int(longest),
                "flat_run_minutes": round(longest * native / 60, 1),
                "flag": bool(s.min() == s.max()) or longest >= TH.flatline_min_run,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Outliers: robust (MAD) + physically impossible
# --------------------------------------------------------------------------- #
def _mad_z(s: pd.Series) -> pd.Series:
    """Robust z-score using median and Median Absolute Deviation.

    z = 0.6745 * (x - median) / MAD.  The 0.6745 factor rescales MAD so that
    for Gaussian data it matches the standard deviation, letting the usual
    "z > k" intuition carry over. Robust because median/MAD have a 50%
    breakdown point: up to half the data can be garbage without moving them,
    unlike mean/std which a single huge spike inflates.
    """
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0 or np.isnan(mad):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return 0.6745 * (s - med) / mad


def outlier_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Statistical outliers (MAD-z) and physically-impossible values per channel."""
    rows = []
    for key, df in frames.items():
        meas = config.MEASUREMENTS[key]
        for col in df.columns:
            s = df[col].dropna()
            if s.empty:
                continue
            z = _mad_z(s)
            n_stat = int((z.abs() > TH.mad_z_thresh).sum())
            n_phys = int(((s < meas.phys_lo) | (s > meas.phys_hi)).sum())
            rows.append({
                "measurement": key,
                "raw_channel": col,
                "n_valid": int(s.size),
                "n_stat_outliers": n_stat,
                "stat_outlier_pct": round(100 * n_stat / s.size, 3),
                "n_phys_impossible": n_phys,
                "phys_bounds": f"[{meas.phys_lo}, {meas.phys_hi}] {meas.unit}",
                "flag": n_phys > 0,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Physics consistency (the internal cross-check oracle)
# --------------------------------------------------------------------------- #
def physics_report(master: pd.DataFrame) -> pd.DataFrame:
    """Test the two identities that any correct meter must satisfy.

        Power triangle:  S == sqrt(P^2 + Q^2)
        Ohm/definition:  S == V * I           (single-phase apparent power)

    Operates on the aligned master (all quantities on one grid). For each
    channel we report the median absolute percentage error of both identities.
    A large error means the five files disagree about the same physical
    channel -> alignment fault, wrong scaling, or a mislabeled sensor.
    """
    rows = []
    channels = sorted({c.rsplit(" :: ", 1)[0] for c in master.columns})
    for ch in channels:
        def col(m):
            name = f"{ch} :: {m}"
            return master[name] if name in master.columns else None

        P, Q, S, V, I = (col(m) for m in ("P", "Q", "S", "V", "I"))
        rec = {"raw_channel": ch}

        if P is not None and Q is not None and S is not None:
            s_hat = np.sqrt(P**2 + Q**2)
            err = (100 * (S - s_hat).abs() / S.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            rec["triangle_med_err_pct"] = round(float(err.median()), 2)
        else:
            rec["triangle_med_err_pct"] = np.nan

        if V is not None and I is not None and S is not None:
            s_hat = V * I
            err = (100 * (S - s_hat).abs() / S.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            rec["vi_med_err_pct"] = round(float(err.median()), 2)
        else:
            rec["vi_med_err_pct"] = np.nan

        # Power factor from P/S (should lie in [-1, 1]; |PF|>1 is impossible).
        if P is not None and S is not None:
            pf = (P / S.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
            rec["median_power_factor"] = round(float(pf.median()), 3)
            rec["n_impossible_pf"] = int((pf.abs() > 1.001).sum())
        rec["triangle_flag"] = (
            not np.isnan(rec["triangle_med_err_pct"])
            and rec["triangle_med_err_pct"] > TH.power_triangle_tol_pct
        )
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Synthesised per-channel health verdict
# --------------------------------------------------------------------------- #
def sensor_health_report(
    frames: dict[str, pd.DataFrame],
    missing: pd.DataFrame,
    negative: pd.DataFrame,
    flat: pd.DataFrame,
    physics: pd.DataFrame,
) -> pd.DataFrame:
    """Collapse all evidence into ONE human-readable verdict per channel.

    Verdict precedence (worst wins):
        DEAD        -> channel is 100% missing
        FLATLINE    -> globally constant / long stuck run
        REVERSED_CT -> P negative for a large fraction of samples
        INTERMITTENT-> missing fraction above threshold
        SUSPECT     -> physics identities violated
        HEALTHY     -> none of the above
    We evaluate on P where a measurement is device-specific (P is the load
    signature), falling back to S for channels present in every file.
    """
    # index helpers
    miss_p = missing[missing.measurement == "P"].set_index("raw_channel")
    neg_p = negative[negative.measurement == "P"].set_index("raw_channel")
    flat_p = flat[flat.measurement == "P"].set_index("raw_channel")
    phys = physics.set_index("raw_channel")

    rows = []
    for ch in config.CHANNELS:
        raw = ch.raw
        verdict, reasons = "HEALTHY", []

        m = miss_p.loc[raw] if raw in miss_p.index else None
        ng = neg_p.loc[raw] if raw in neg_p.index else None
        fl = flat_p.loc[raw] if raw in flat_p.index else None
        ph = phys.loc[raw] if raw in phys.index else None

        miss_frac = (m["missing_pct"] / 100) if m is not None else np.nan
        neg_frac = (ng["negative_pct"] / 100) if ng is not None else np.nan

        if m is not None and m["all_missing"]:
            verdict = "DEAD"; reasons.append("100% missing")
        elif fl is not None and (fl["is_globally_flat"] or fl["flag"]):
            verdict = "FLATLINE"
            reasons.append("globally constant" if fl["is_globally_flat"]
                           else f"stuck {fl['flat_run_minutes']} min")
        elif ng is not None and not np.isnan(neg_frac) and neg_frac >= TH.reversed_ct_frac:
            verdict = "REVERSED_CT"; reasons.append(f"{ng['negative_pct']}% P<0")
        elif not np.isnan(miss_frac) and miss_frac >= TH.intermittent_frac:
            verdict = "INTERMITTENT"; reasons.append(f"{m['missing_pct']}% missing")
        elif ph is not None and bool(ph.get("triangle_flag", False)):
            verdict = "SUSPECT"; reasons.append(
                f"power-triangle err {ph['triangle_med_err_pct']}%")

        rows.append({
            "store": ch.store,
            "category": ch.category,
            "device": ch.device,
            "raw_channel": raw,
            "is_mixed_channel": ch.is_mixed,
            "missing_pct": None if m is None else m["missing_pct"],
            "negative_pct_P": None if ng is None else ng["negative_pct"],
            "median_power_factor": None if ph is None else ph.get("median_power_factor"),
            "verdict": verdict,
            "reason": "; ".join(reasons) if reasons else "nominal",
        })
    return pd.DataFrame(rows).sort_values(["store", "category", "device"]).reset_index(drop=True)
