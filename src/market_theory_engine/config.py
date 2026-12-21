"""Immutable configuration for Market Theory Engine v1.3.

Replaces all module-level mutable globals from earlier versions with a single frozen dataclass.
"""
from __future__ import annotations

from dataclasses import dataclass, field


DEFAULT_DAYS = 730
MIN_DAYS = 60
PRESAMPLE_DAYS = 20

# Active default families (dead FLOW-STATE removed so it does not consume Bonferroni alpha or CPU).
DEFAULT_FAMILIES = (
    "CLOCK-LOC",
    "CLOCK-FLOC",
    "PERIODIC",
    "STATE-X",
    "CLOCK-RET",
    "DATED",
)

DEFAULT_COND_SET = (
    "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
    "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI",
)

DEFAULT_ZONES = ("UTC", "NY", "LON")

# Default baseline ladder candidate set (chosen purely by prequential MDL code length).
DEFAULT_BSTAR_MEMBERS = ("B1MT", "B1MTL", "B1MG", "B1MGL", "B2C", "B2CL")
DEFAULT_DAILY_BSTAR_MEMBERS = ("B0", "B1MG0", "B1MT0", "B1HAR0", "B2C0", "B1MG", "B1MT")
DEFAULT_BSTAR_FORCE = "B1MT|B1MTL|B1MG|B1MGL|B2C|B2CL@zones"


@dataclass(frozen=True)
class EngineConfig:
    """Frozen, immutable engine configuration. Zero global state."""

    # Time & span
    default_days: int = DEFAULT_DAYS
    min_days: int = MIN_DAYS
    presample_days: int = PRESAMPLE_DAYS

    # Baseline B*
    bstar_members: tuple[str, ...] = DEFAULT_BSTAR_MEMBERS
    daily_bstar_members: tuple[str, ...] = DEFAULT_DAILY_BSTAR_MEMBERS
    daily_ridge_lambda: float = 10.0
    bstar_zones: tuple[str, ...] = DEFAULT_ZONES
    bstar_force: str = DEFAULT_BSTAR_FORCE
    season_shrink: bool = True
    season_harmonics: int = 6
    season_w_blocks: int = 26
    season_w_min_blocks: int = 4
    garch_cap: int = 400_000
    flow_tod_mean_mdl: bool = True       # MDL-selectable EB-shrunk ToD mean for flow factor
    use_ohlc_range_mdl: bool = True      # MDL-selectable Parkinson range innovation when OHLC exists
    use_vol_surprise_mdl: bool = False   # optional volume-surprise volatility innovation (off by default)
    causal_return_forecast: bool = True  # strictly forbid contemporaneous flow_t in return prediction
    var_window_days: int = 30
    var_shrink_m0: float = 200.0         # EB shrinkage weight toward theoretical nu/(nu-2)
    var_clip_u: float = 100.0            # winsorize single-bar u = z^2 only inside c_t moment factor
    var_mode: str = "eb_winsor"          # "raw" | "eb_winsor" | "ewma" | "model"
    aci_gamma: float = 0.01              # Gibbs-Candes Adaptive Conformal Inference step size
    aci_alpha: float = 0.10              # nominal miscoverage (0.10 -> 90% interval)

    # Discovery families
    alpha: float = 0.01
    n_rot: int = 600
    max_steps: int = 5
    families: tuple[str, ...] = DEFAULT_FAMILIES
    cond: bool = True
    cond_set: tuple[str, ...] = DEFAULT_COND_SET
    cs_zones: tuple[str, ...] = DEFAULT_ZONES
    prior_n0: float = 30.0
    fit_min_past: int = 0
    date_alpha: float = 0.02             # significance level for structural break dating
    dated_vol: bool = True               # allow VOL kernel in DATED family (+1 bit in l_struct)
    oov: bool = False

    # State-X upgrades
    statex_levels: tuple[float, ...] = (0.05, 0.01, 0.001)
    statex_wposts: tuple[int, ...] = (3, 6, 12, 24, 72)
    statex_exclude: tuple[str, ...] = ("SHOCK",)
    statex_split_null: bool = True
    statex_signed: bool = True
    statex_event_levels: bool = True
    statex_flow_level: bool = True
    statex_magap: bool = True
    statex_exo: bool = True
    statex_const_rival: bool = True
    statex_hac: bool = True
    own_vol_background: bool = True
    own_flow_background: bool = True
    vol_rival: bool = True

    # Execution
    n_jobs: int = 1
    extra: dict = field(default_factory=dict)
