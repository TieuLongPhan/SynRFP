"""Rebuild main-paper Fig. 3 from the saved score tables."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code" / d) for d in ("", "figures", "tables", "analysis", "schematics")]

import matplotlib

matplotlib.use("Agg")
import pandas as pd

import refresh_figures as rf

source = ROOT / "data/benchmark_refresh/source_data"
extras = {"factorial_best_config": pd.read_csv(source / "factorial_best_config.csv")}
rf.construction_rows(ROOT / "figures/si/benchmark", pd.read_csv(source / "mode_wins.csv"), None,
                     pd.read_csv(source / "context_score_changes.csv"), extras)
