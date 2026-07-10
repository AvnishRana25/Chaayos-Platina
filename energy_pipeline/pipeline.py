"""
pipeline.py
===========
The orchestrator. Wires the pure stages together in dependency order and
persists every artefact. This is the ONLY module with side effects at module
scope-free `run()` — everything it calls is a plain function, so the whole
pipeline is one readable top-to-bottom story.

Run order:
    load -> validate -> align/master -> derive -> aggregate -> report -> plot
"""
from __future__ import annotations

import pandas as pd

from . import (aggregation, alignment, config, loading, plotting,
               reporting, validation)


def run(make_plots: bool = True) -> dict:
    art = {}          # collected artefact paths / objects
    R, T = config.REPORT_DIR, config.TABLE_DIR

    # ---------- 1. LOAD -------------------------------------------------- #
    frames, infos = loading.load_all()
    reporting.write_csv(reporting.load_provenance(infos), R / "load_provenance.csv")
    reporting.write_csv(reporting.equipment_metadata(), R / "equipment_metadata.csv")

    # ---------- 2. VALIDATE (on native grids) --------------------------- #
    ts_rep = validation.timestamp_report(frames)
    miss_rep = validation.missing_report(frames)
    neg_rep = validation.negative_report(frames)
    flat_rep = validation.flatline_report(frames)
    out_rep = validation.outlier_report(frames)
    reporting.write_csv(ts_rep,   R / "timestamp_report.csv")
    reporting.write_csv(miss_rep, R / "missing_value_report.csv")
    reporting.write_csv(neg_rep,  R / "negative_report.csv")
    reporting.write_csv(flat_rep, R / "flatline_report.csv")
    reporting.write_csv(out_rep,  R / "outlier_report.csv")

    # ---------- 3. ALIGN + MASTER --------------------------------------- #
    grid = alignment.build_canonical_index(frames)
    aligned = alignment.align_to_grid(frames, grid)
    master = alignment.build_master_wide(aligned)
    master = alignment.add_derived_columns(master)
    master.to_csv(config.OUT_DIR / "master.csv")
    art["master_shape"] = master.shape

    # physics + health need the aligned master
    phys_rep = validation.physics_report(master)
    health = validation.sensor_health_report(frames, miss_rep, neg_rep, flat_rep, phys_rep)
    reporting.write_csv(phys_rep, R / "physics_consistency_report.csv")
    reporting.write_csv(health,   R / "sensor_health_report.csv")

    # consolidated data-quality report (one row per channel, all flags joined)
    dq = _data_quality_rollup(miss_rep, neg_rep, flat_rep, out_rep, health)
    reporting.write_csv(dq, R / "data_quality_report.csv")

    # ---------- 4. AGGREGATE -------------------------------------------- #
    stats = aggregation.summary_statistics(master)
    daily = aggregation.energy_by_period(master, "D")
    weekly = aggregation.energy_by_period(master, "W")
    monthly = aggregation.energy_by_period(master, "ME")
    recon = aggregation.mains_vs_subload_reconciliation(daily)
    reporting.write_csv(stats,   T / "summary_statistics.csv")
    reporting.write_csv(daily,   T / "energy_daily.csv")
    reporting.write_csv(weekly,  T / "energy_weekly.csv")
    reporting.write_csv(monthly, T / "energy_monthly.csv")
    reporting.write_csv(recon,   T / "mains_subload_reconciliation.csv")
    aggregation.category_energy_pivot(daily).to_csv(T / "category_energy_pivot_daily.csv")

    # ---------- 5. PLOTS ------------------------------------------------ #
    if make_plots:
        plots = []
        plots.append(plotting.mains_timeseries(master))
        plots.append(plotting.missing_heatmap(master))
        for st in ("A", "B", "C"):
            plots.append(plotting.category_stack(master, st))
        plots.append(plotting.daily_energy_bars(daily))
        # pick the highest-energy Mains for the LDC / changepoint demos
        top_mains = (daily[daily.category == config.CAT_MAINS]
                     .groupby("raw_channel")["energy_kwh"].sum().idxmax())
        ldc = aggregation.load_duration_table(master, top_mains)
        plots.append(plotting.load_duration(ldc, top_mains))
        plots.append(plotting.power_factor_hist(master))
        plots.append(plotting.changepoint(master, top_mains))
        art["plots"] = [str(p) for p in plots]

    art["health"] = health
    art["reconciliation"] = recon
    art["timestamp_report"] = ts_rep
    return art


def _data_quality_rollup(miss, neg, flat, out, health) -> pd.DataFrame:
    """Join the P-grid flags into a single per-channel scorecard."""
    def p(df):
        return df[df.measurement == "P"].set_index("raw_channel")
    m, n, f, o = p(miss), p(neg), p(flat), p(out)
    rows = []
    for ch in config.CHANNELS:
        r = ch.raw
        rows.append({
            "store": ch.store, "category": ch.category, "device": ch.device,
            "raw_channel": r,
            "missing_pct": m.loc[r, "missing_pct"] if r in m.index else None,
            "negative_pct": n.loc[r, "negative_pct"] if r in n.index else None,
            "globally_flat": bool(f.loc[r, "is_globally_flat"]) if r in f.index else None,
            "longest_flat_min": f.loc[r, "flat_run_minutes"] if r in f.index else None,
            "stat_outliers": int(o.loc[r, "n_stat_outliers"]) if r in o.index else None,
            "phys_impossible": int(o.loc[r, "n_phys_impossible"]) if r in o.index else None,
        })
    dq = pd.DataFrame(rows)
    verdicts = health.set_index("raw_channel")["verdict"]
    dq["verdict"] = dq["raw_channel"].map(verdicts)
    return dq.sort_values(["store", "category", "device"]).reset_index(drop=True)
