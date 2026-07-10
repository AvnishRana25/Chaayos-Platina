"""
config.py
=========
Single source of truth for the whole pipeline.

Everything that a human might want to change WITHOUT reading code lives here:
    * where the raw files are and where outputs go,
    * the physical meaning + expected units of each measurement,
    * physically-plausible bounds used by the validators,
    * the equipment taxonomy that turns cryptic column names into
      (store, category, device) triples.

Design principle: NO business logic in this file. It only declares facts.
Keeping configuration declarative means the same code can analyse a second,
third or hundredth store just by editing (or generating) this file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent          # project root
RAW_DIR = ROOT                                          # raw CSVs live here
OUT_DIR = ROOT / "outputs"
REPORT_DIR = OUT_DIR / "reports"
PLOT_DIR = OUT_DIR / "plots"
TABLE_DIR = OUT_DIR / "tables"

for _d in (OUT_DIR, REPORT_DIR, PLOT_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# 2. Measurements (one raw CSV per electrical quantity)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Measurement:
    """Metadata describing one electrical quantity / raw file."""
    key: str                # short code used inside the pipeline
    filename: str           # source CSV
    unit: str               # engineering unit
    long_name: str
    # A physically-plausible operating window [lo, hi]. Anything outside is
    # flagged by the validators as "physically impossible", which is a much
    # stronger statement than a statistical outlier.
    phys_lo: float
    phys_hi: float
    # True if genuinely-negative values are physically meaningful
    # (reactive power can be capacitive => negative; real power on a passive
    #  load should not be, so a negative P is a red flag / reversed CT).
    negative_ok: bool


MEASUREMENTS: dict[str, Measurement] = {
    "P": Measurement("P", "P.csv", "W", "Active (real) power",
                     phys_lo=-500.0, phys_hi=60_000.0, negative_ok=False),
    "S": Measurement("S", "S.csv", "VA", "Apparent power",
                     phys_lo=0.0, phys_hi=60_000.0, negative_ok=False),
    "Q": Measurement("Q", "Q.csv", "VAR", "Reactive power",
                     phys_lo=-60_000.0, phys_hi=60_000.0, negative_ok=True),
    "I": Measurement("I", "Current.csv", "A", "RMS line current",
                     phys_lo=0.0, phys_hi=300.0, negative_ok=False),
    "V": Measurement("V", "VRMS.csv", "V", "RMS line voltage",
                     phys_lo=180.0, phys_hi=270.0, negative_ok=False),
}

# The two measurements we trust as the fundamental "primary" grid (fast, 20 s)
PRIMARY_KEYS = ("P", "S", "I")
# Measurements natively logged on a slower grid (120 s) that must be re-gridded
SECONDARY_KEYS = ("Q", "V")

TIME_COL = "Time"


# --------------------------------------------------------------------------- #
# 3. Equipment taxonomy
# --------------------------------------------------------------------------- #
# Four load categories requested by the brief.
CAT_HVAC = "HVAC"
CAT_REFRIG = "Refrigeration"
CAT_KITCHEN = "Kitchen"
CAT_MAINS = "Main Feeder"

# Map each *raw* column name -> (store, category, is_mixed_channel).
# `is_mixed` flags a physical channel that meters two devices of different
# categories at once (e.g. an oven and an AC on one breaker). We assign the
# category of the DOMINANT (higher-power) device but keep the flag so that
# category roll-ups can be reported with an honest caveat.
@dataclass(frozen=True)
class Channel:
    raw: str
    store: str
    category: str
    device: str
    is_mixed: bool = False


def _c(raw, store, cat, device, mixed=False) -> Channel:
    return Channel(raw, store, cat, device, mixed)


CHANNELS: list[Channel] = [
    # ---- Store A ----
    _c("A_Fryer - 1,2",                    "A", CAT_KITCHEN, "Fryer 1,2"),
    _c("A_Dry Scrubber + Air washer",      "A", CAT_HVAC,    "Dry Scrubber + Air Washer"),
    _c("A_Electric Kadhai",                "A", CAT_KITCHEN, "Electric Kadhai"),
    _c("A_Bain Marie - 1, Grill - 1",      "A", CAT_KITCHEN, "Bain Marie 1 + Grill 1"),
    _c("A_MerryChef, Cassette AC-1",       "A", CAT_KITCHEN, "MerryChef + Cassette AC-1", mixed=True),
    _c("A_Combi Oven",                     "A", CAT_KITCHEN, "Combi Oven"),
    _c("A_ODU (Outdoor Unit) + TFA Panel", "A", CAT_HVAC,    "ODU + TFA Panel"),
    _c("A_Mains",                          "A", CAT_MAINS,   "Mains"),
    # ---- Store B ----
    _c("B_Dry Scrubber + Air washer",      "B", CAT_HVAC,    "Dry Scrubber + Air Washer"),
    _c("B_Electric Kadhai",                "B", CAT_KITCHEN, "Electric Kadhai"),
    _c("B_Freezer",                        "B", CAT_REFRIG,  "Freezer"),
    _c("B_Combi Oven",                     "B", CAT_KITCHEN, "Combi Oven"),
    _c("B_ODU (Outdoor Unit) + TFA Panel", "B", CAT_HVAC,    "ODU + TFA Panel"),
    _c("B_Cassette AC-2",                  "B", CAT_HVAC,    "Cassette AC-2"),
    _c("B_Mains",                          "B", CAT_MAINS,   "Mains"),
    # ---- Store C ----
    _c("C_Dry Scrubber + Air washer",      "C", CAT_HVAC,    "Dry Scrubber + Air Washer"),
    _c("C_Electric Kadhai",                "C", CAT_KITCHEN, "Electric Kadhai"),
    _c("C_Bain Marie-2",                   "C", CAT_KITCHEN, "Bain Marie 2"),
    _c("C_Cassette AC - 3",                "C", CAT_HVAC,    "Cassette AC-3"),
    _c("C_Ice Machine, Air curtain",       "C", CAT_REFRIG,  "Ice Machine + Air Curtain", mixed=True),
    _c("C_Combi Oven",                     "C", CAT_KITCHEN, "Combi Oven"),
    _c("C_Refrigeration 1,2",              "C", CAT_REFRIG,  "Refrigeration 1,2"),
    _c("C_ODU (Outdoor Unit) + TFA Panel", "C", CAT_HVAC,    "ODU + TFA Panel"),
    _c("C_Motor",                          "C", CAT_KITCHEN, "Motor"),
    _c("C_Mains",                          "C", CAT_MAINS,   "Mains"),
]

# Fast lookup: raw column name -> Channel
CHANNEL_BY_RAW: dict[str, Channel] = {ch.raw: ch for ch in CHANNELS}


# --------------------------------------------------------------------------- #
# 3b. PHASE MODEL  (important: A/B/C are the three PHASES of ONE 3-phase supply
#     to a SINGLE cafe — they are NOT three stores/zones).
# --------------------------------------------------------------------------- #
# A load whose base name appears under all three phase prefixes is a genuine
# 3-phase load metered per phase (its total power = sum of the three phases).
# A load appearing under only one prefix is a single-phase load wired to that
# phase. This distinction drives whole-store roll-ups and phase-balance checks.
def _phase_of(raw: str) -> str:
    return raw.split("_", 1)[0]


def _base_of(raw: str) -> str:
    return raw.split("_", 1)[1]


_base_phase_count: dict[str, set[str]] = {}
for _ch in CHANNELS:
    _base_phase_count.setdefault(_base_of(_ch.raw), set()).add(_phase_of(_ch.raw))

# Base names that are true 3-phase loads (present on A, B and C).
THREE_PHASE_LOADS: set[str] = {b for b, ph in _base_phase_count.items() if ph == {"A", "B", "C"}}


def is_three_phase(raw: str) -> bool:
    """True if this channel belongs to a load metered on all three phases."""
    return _base_of(raw) in THREE_PHASE_LOADS


PHASES = ("A", "B", "C")
MAINS_CHANNELS = tuple(f"{p}_Mains" for p in PHASES)


# --------------------------------------------------------------------------- #
# 4. Validation thresholds (all tunable in one place)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Thresholds:
    # A gap is "real" when the observed step exceeds this multiple of the
    # expected sampling interval.
    gap_factor: float = 1.5
    # Minimum consecutive identical samples to call a stretch a "flatline".
    flatline_min_run: int = 30           # 30 * 20 s == 10 minutes stuck
    # Robust-z (median/MAD) threshold for statistical outliers.
    mad_z_thresh: float = 8.0
    # Channel is "mostly dead / intermittent" above this missing fraction.
    intermittent_frac: float = 0.30
    # Fraction of P samples that must be negative to suspect a reversed CT.
    reversed_ct_frac: float = 0.40
    # Tolerance (%) allowed on the power-triangle identity S^2 = P^2 + Q^2.
    power_triangle_tol_pct: float = 5.0
    # Tolerance window (seconds) when snapping the 120 s grid onto the 20 s grid.
    align_tolerance_s: int = 60


THRESHOLDS = Thresholds()

# Canonical fast grid interval (seconds). Detected at runtime too, but this is
# the design expectation and is used for energy integration.
EXPECTED_INTERVAL_S = 20
