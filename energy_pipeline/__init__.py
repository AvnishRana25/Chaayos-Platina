"""
energy_pipeline
===============
A reusable, modular energy-analysis framework for commercial restaurant
sub-metering data. Designed to run unchanged across many stores.

Stages (each in its own module, each independently testable):
    config      - declarative paths, units, bounds, equipment taxonomy
    loading     - defensive ingestion (BOM, dtypes, dup/interval detection)
    validation  - timestamp / missing / negative / flatline / outlier / physics
    alignment   - re-grid the dual-sampling files into one master DataFrame
    aggregation - energy integration + daily/weekly/monthly summaries
    plotting    - publication-quality figures
    reporting   - metadata + CSV materialisation
    pipeline    - orchestrator: `from energy_pipeline import pipeline; pipeline.run()`
"""
from . import (aggregation, alignment, config, loading, plotting,  # noqa: F401
               reporting, validation, pipeline)

__all__ = ["config", "loading", "validation", "alignment",
           "aggregation", "plotting", "reporting", "pipeline"]
