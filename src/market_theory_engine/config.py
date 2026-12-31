"""Immutable configuration for Market Theory Engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field


class _Default(int):
    """A window that the user did not choose. Daily scans may then use more history."""


DEFAULT_DAYS = _Default(730)
MIN_DAYS = 60
PRESAMPLE_DAYS = 20

# Default families. Each one shares the false-claim budget, so an unproductive family costs power.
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
    daily_forecast_member: str = "B1HX0"  # forecast() on daily or coarser bars; "" = old behaviour (ladder pick)
    daily_day_factor: bool = True         # weekend width factor for the daily forecast model
    daily_forecast_ridge: float = 100.0   # pull of the daily weights towards hx.PRIOR (fades as history grows)
    daily_forecast_persistence: float = 0.95   # many days ahead: share of the gap to the long-run level kept per bar
    intraday_forecast_member: str = "B1IX@NY"  # forecast() on 60-minute to 4-hour bars: second model, share by past score; "" = old behaviour (ladder pick)
    short_bar_forecast_member: str = "B1IX@NY"  # forecast() on 5- and 15-minute bars: second model for the next hour, share by past score; "" = old behaviour
    intraday_forecast_persistence: float = 0.98   # many bars ahead: share of the gap to the long-run level kept per bar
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
    n_jobs: int = 1                      # cores for one call; the output does not depend on it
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

    # State-X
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

    # Exact search
    exact: bool = False                  # add the exact whole-day-flip families (always on from bars of one hour)
    exact_families: tuple[str, ...] = ("EXACT-STATE", "EXACT-CLOCK", "EXACT-CYCLE", "EXACT-DRIVE", "EXACT-SIGNED")
    exact_targets: tuple[str, ...] = ("PRICE", "FLOW", "VOL")
    exact_entry_lag: int = 0             # bars between the signal and the entry
    exact_levels: tuple[float, ...] = (0.05, 0.01, 0.002)
    exact_wposts: tuple[int, ...] = (3, 12, 48)
    exact_clock_wposts: tuple[int, ...] = (1, 3, 6, 12, 24)
    exact_order: int = 1                 # 2 = also "extreme state AND a second state in its outer third"
    exact_pair_level: float = 0.01       # only levels at or below this one get a second condition
    exact_search_alpha: float = 0.20     # loose search; the claim itself is decided on unseen data at alpha
    own_tries: int = 1                   # searches with different own columns on these prices so far, this one included (``scan`` counts them)
    exact_alpha: float = 0.001           # total false-claim budget of one exact search (search and check together)
    exact_confirm_cap: float = 0.01      # the final check is never easier than this, however strong the search was
    exact_search_p: float = 0.005        # a rule needs at least this search evidence to reach the final check
    exact_day_harmonics: int = 8         # smooth daily shape removed from volatility and flow before clock tests
    exact_flips: int = 500
    exact_max_rules: int = 25
    exact_seed: int = 90_000_001
    exact_bstar: tuple[str, str] = ("B2C@UTC", "B1MT@UTC")   # fixed baseline ("ladder" = full ladder)

    # Execution
    extra: dict = field(default_factory=dict)
