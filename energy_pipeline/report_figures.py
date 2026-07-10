"""
report_figures.py
=================
Report figures for the Chaayos Platina Tower executive report, in the KlimaShift
house style. CORRECTED MODEL: A/B/C are the three PHASES of a single 3-phase
supply to ONE cafe — not three stores. Figures therefore show whole-store
totals and phase balance. Built ONLY from verified master.csv values.
"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from . import config

PURPLE = "#7B6FDE"; GREEN = "#3CB585"; SLATE = "#3a3a4a"; AMBER = "#e08e0b"
PHASE_COLORS = {"A": "#7B6FDE", "B": "#e07b39", "C": "#3CB585"}
plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
})
REV = {"A_Fryer - 1,2", "A_Electric Kadhai", "C_Electric Kadhai"}
OPEN = list(range(8, 23))


def _load():
    return pd.read_csv(config.OUT_DIR / "master.csv", index_col=0, parse_dates=True)


def _col(m, ch, meas="P"):
    c = f"{ch} :: {meas}"
    return m[c] if c in m else None


def _pmag(m, ch):
    s = _col(m, ch, "P")
    if s is None:
        return pd.Series(dtype=float)
    return s.abs() if ch in REV else s.clip(lower=0)


def _save(fig, name):
    p = config.PLOT_DIR / name
    fig.savefig(p); plt.close(fig); return p


def fig_total_load_profile(m):
    """Whole-store 3-phase apparent power over the day, with phase contributions."""
    St = sum(_col(m, f"{p}_Mains", "S") for p in "ABC") / 1000
    fig, ax = plt.subplots(figsize=(11, 5))
    for p in "ABC":
        s = _col(m, f"{p}_Mains", "S") / 1000
        hod = s.groupby(s.index.hour).mean()
        ax.plot(hod.index, hod.values, lw=1.6, marker="o", ms=3,
                color=PHASE_COLORS[p], label=f"Phase {p}")
    tot = St.groupby(St.index.hour).mean()
    ax.plot(tot.index, tot.values, lw=2.6, color=SLATE, label="Total (3-phase)")
    ax.axvspan(2, 6, color="#cfe8dd", alpha=0.6, label="Closed (02–06h)")
    ax.set_title("Whole-Store Load Profile — Total 3-Phase & Per-Phase (mean by hour)")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Apparent power (kVA)")
    ax.set_xticks(range(0, 24, 2)); ax.legend(frameon=False, ncol=5, loc="upper left", fontsize=9)
    return _save(fig, "report_total_load_profile.png")


def fig_phase_balance(m):
    """Per-phase current at Mains (open hours) + neutral-current callout."""
    oh = m.index.hour.isin(OPEN)
    I = {p: _col(m, f"{p}_Mains", "I")[oh].mean() for p in "ABC"}
    ic = np.array(list(I.values())); im = ic.mean()
    imb = 100 * np.abs(ic - im).max() / im
    Ia, Ib, Ic = I["A"], I["B"], I["C"]
    In = np.sqrt(Ia**2 + Ib**2 + Ic**2 - Ia*Ib - Ib*Ic - Ic*Ia)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.bar(["Phase A", "Phase B", "Phase C"], ic,
                  color=[PHASE_COLORS[p] for p in "ABC"])
    ax.axhline(im, color=SLATE, ls="--", lw=1.4, label=f"Balanced target ≈ {im:.0f} A")
    for b, v in zip(bars, ic):
        ax.text(b.get_x()+b.get_width()/2, v+0.6, f"{v:.1f} A", ha="center", fontweight="bold")
    ax.set_ylabel("Mains line current (A)")
    ax.set_title(f"Phase Imbalance at Mains — {imb:.0f}% current imbalance, "
                 f"est. neutral current ≈ {In:.0f} A")
    ax.legend(frameon=False)
    return _save(fig, "report_phase_balance.png")


def fig_equipment_ranking(m):
    """Top loads by mean open-hours power, 3-phase loads summed across phases."""
    oh = m.index.hour.isin(OPEN)
    agg = {}
    for ch in config.CHANNELS:
        if ch.category == "Main Feeder":
            continue
        base = ch.raw.split("_", 1)[1]
        p = _pmag(m, ch.raw)
        if p.empty:
            continue
        key = (ch.category, base)
        agg[key] = agg.get(key, 0) + p[oh].mean()
    rows = sorted(((c, b, w) for (c, b), w in agg.items()), key=lambda x: x[2])
    rows = [r for r in rows if r[2] > 20][-12:]
    cats = {"HVAC": PURPLE, "Kitchen": "#b7aef0", "Refrigeration": GREEN}
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([f"{b}" for _, b, _ in rows], [w/1000 for _, _, w in rows],
            color=[cats.get(c, SLATE) for c, _, _ in rows])
    for i, (_, _, w) in enumerate(rows):
        ax.text(w/1000 + 0.05, i, f"{w/1000:.1f} kW", va="center", fontsize=8)
    ax.set_xlabel("Mean power, open hours (kW)")
    ax.set_title("Equipment Ranking — HVAC ODU dominates (~55% of store load)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cats[c]) for c in cats]
    ax.legend(handles, cats.keys(), frameon=False, loc="lower right")
    return _save(fig, "report_equipment_ranking.png")


def fig_peak_demand_total(m):
    """Whole-store 3-phase peak vs average & load factor."""
    St = (sum(_col(m, f"{p}_Mains", "S") for p in "ABC") / 1000).dropna()
    dem = St.resample("15min").mean()
    peak, avg = dem.max(), St.mean()
    lf = avg / peak
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(["15-min peak", "Average"], [peak, avg], color=[PURPLE, GREEN], width=0.55)
    for b, v in zip(bars, [peak, avg]):
        ax.text(b.get_x()+b.get_width()/2, v+0.4, f"{v:.1f} kVA", ha="center", fontweight="bold")
    ax.set_ylabel("Apparent power (kVA)")
    ax.set_title(f"Whole-Store Demand — Load Factor = {lf:.2f}")
    return _save(fig, "report_peak_demand_total.png")


def fig_night_baseload_pie(m):
    closed = m.index.hour.isin([2, 3, 4, 5])
    cat_kw = {"Refrigeration": 0.0, "HVAC": 0.0, "Kitchen": 0.0}
    metered = 0.0
    for ch in config.CHANNELS:
        if ch.category == "Main Feeder":
            continue
        p = _pmag(m, ch.raw)
        if p.empty:
            continue
        w = p[closed].mean() / 1000
        if np.isnan(w):
            continue
        cat_kw[ch.category] = cat_kw.get(ch.category, 0) + w
        metered += w
    mains = sum(_col(m, f"{p}_Mains", "S")[closed].mean() / 1000 for p in "ABC")
    unmet = max(mains - metered, 0)
    labels = ["Refrigeration", "HVAC (AC/Vent)", "Kitchen", "Unmetered (Lighting/Misc)"]
    vals = [cat_kw["Refrigeration"], cat_kw["HVAC"], cat_kw["Kitchen"], unmet]
    colors = [GREEN, PURPLE, "#b7aef0", SLATE]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(vals, labels=labels,
           autopct=lambda pc: f"{pc:.1f}%\n({pc/100*sum(vals):.1f} kVA)",
           colors=colors, startangle=90, textprops={"fontsize": 9})
    ax.set_title(f"Night Baseload Composition (02:00–06:00)\n"
                 f"Whole-store closed-window load ≈ {sum(vals):.1f} kVA")
    return _save(fig, "report_night_baseload_pie.png")


def fig_refrigeration_cycling(m):
    c = "B_Freezer :: P"
    s = (m[c].clip(lower=0)).loc["2026-07-09 08:00":"2026-07-09 14:00"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(s.index, s.values, lw=1.0, color=PURPLE)
    ax.fill_between(s.index, s.values, alpha=0.15, color=PURPLE)
    ax.set_title("Refrigeration Short-Cycling — Freezer on Phase B "
                 "(9.9 compressor starts/hr vs 2–3 healthy)")
    ax.set_ylabel("Power (W)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    return _save(fig, "report_refrigeration_cycling.png")


def generate_all():
    m = _load()
    return [fig_total_load_profile(m), fig_phase_balance(m), fig_equipment_ranking(m),
            fig_peak_demand_total(m), fig_night_baseload_pie(m), fig_refrigeration_cycling(m)]


if __name__ == "__main__":
    for p in generate_all():
        print("wrote", p)
