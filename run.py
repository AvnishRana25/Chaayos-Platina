"""
run.py — entry point.

Usage:
    python run.py            # full pipeline + plots
    python run.py --no-plots # skip figures (faster CI / smoke test)
"""
import sys
from energy_pipeline import pipeline

if __name__ == "__main__":
    make_plots = "--no-plots" not in sys.argv
    art = pipeline.run(make_plots=make_plots)

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Master dataframe shape: {art['master_shape']}")
    print("\n--- Sensor health verdicts ---")
    h = art["health"]
    print(h["verdict"].value_counts().to_string())
    print("\nChannels needing attention:")
    bad = h[h["verdict"] != "HEALTHY"][["store", "device", "verdict", "reason"]]
    print(bad.to_string(index=False) if not bad.empty else "  (none)")
    if make_plots:
        print(f"\n{len(art.get('plots', []))} plots written to outputs/plots/")
