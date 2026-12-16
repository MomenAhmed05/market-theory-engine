"""Market Theory Engine: mechanism discovery and density forecasting for 5-minute market data.

    import market_theory_engine as mte
    findings = mte.scan("bars.parquet")       # discovered mechanisms (readable programs)
    fc = mte.forecast("bars.parquet")         # per-bar conditional Student-t density forecast
"""
from .api import DEFAULT_DAYS, MIN_DAYS, __version__, describe, forecast, prepare, scan

__all__ = ["DEFAULT_DAYS", "MIN_DAYS", "__version__", "describe", "forecast", "prepare", "scan"]
