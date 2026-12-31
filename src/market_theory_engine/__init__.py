"""Market Theory Engine 1.5: causal forecasting, mechanism discovery, break dating, panel unwind, and market synthesis."""
from .api import __version__, date, describe, forecast, prepare, scan, scan_panel
from .baseline.generator import MTEGenV3
from .config import DEFAULT_DAYS, EngineConfig, MIN_DAYS
from .leaks import check_causal, hygiene
from .stream import MarketStream, build_stream, day_index_from_ts, infer_bar_steps, to_epoch_sec
from .tradeable import tradeable

__all__ = [
    "__version__",
    "DEFAULT_DAYS",
    "MIN_DAYS",
    "EngineConfig",
    "MTEGenV3",
    "MarketStream",
    "build_stream",
    "check_causal",
    "date",
    "describe",
    "forecast",
    "hygiene",
    "prepare",
    "scan",
    "scan_panel",
    "tradeable",
    "day_index_from_ts",
    "infer_bar_steps",
    "to_epoch_sec",
]
