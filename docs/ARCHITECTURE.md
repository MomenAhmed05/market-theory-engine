# Architecture

Market Theory Engine 1.5 is organized as a modular, zero-global-state, in-memory Python package (`src/market_theory_engine/`). Every forecasting and discovery step is strictly **prequential**: any parameter applied to month `b` is fitted on months `< b` only, and return forecasts never use contemporaneous order flow from the same bar.

## Package layout

```text
src/market_theory_engine/
  api.py                 Public API: prepare, forecast, scan, date, scan_panel, tradeable, describe
  config.py              Immutable frozen EngineConfig dataclass (zero module-level mutable state)
  stream.py              In-memory MarketStream builder (pandas 2/3 UTC epoch-second safe)
  intake.py              Reads tables: names of columns, impossible prices, share splits; every change is a note
  view.py                The text of all reports, one place for all commands
  tradeable.py           Fresh-holdout cost-adjusted edge evaluator
  blocks.py              95% ranges from random blocks of days
  leaks.py               Leak guard: own columns that know the future (check_causal, hygiene)
  repeat.py              Repeated checks: list on this computer, stricter limit for a plan, tries with own columns
  power.py               Patterns planted in copies of the user's file (`mte check --power`)
  check.py               One-command workflow (Binance public archive fetch + plain-English verdicts)
  card.py                PNG verdict card renderer
  parallel.py            Several cores with the same numbers on any number of them (n_jobs)
  report.py              Self-contained Markdown & offline HTML report generator
  cli.py                 CLI entry point (`mte check|scan|forecast|date|panel|generate`)
  mcp_server.py          MCP server (`mte-mcp`, 6 tools)
  baseline/
    garch_fast.py        Numba-compiled analytical-gradient L-BFGS-B MLE for Student-t GARCH, TGAS, HAR, B2C_ASYM
    ladder.py            Prequential MDL model-selection ladder + empirical-Bayes winsorized moment variance
    hx.py                Daily forecast: one model with short and long memory, refitted monthly
    intraday.py          The same model for bars of 5 minutes to 4 hours: time of day and volume; shares by past score
    seasonal.py          Empirical-Bayes shrunk intraday x day-type seasonality (UTC / NY / LON DST-aware)
    student_t.py         Student-t log-density, score, and tail utilities
    generator.py         Calibrated synthetic market generator (MTEGenV3)
  discovery/
    pipeline.py          In-memory two-stage search/confirm pipeline + harmonic flow detrending + deduplication
    families.py          CLOCK-LOC/VOL/FLOC, CLOCK-RET, PERIODIC, DATED (LOC+VOL), STATE-X
    fitting.py           Joint prequential MAP fitter (location + log-scale, directional sign enforcement)
    nulls.py             Sequential Besag-Clifford null calibration, holiday-safe non-day shifts, GPD tail fallback
    program.py           Canonical Program dataclass and episode-bar extraction
    dating.py            Segment-selective clock scanner + autocorrelation-safe block-permutation CUSUM break dater
    oov.py               Self-calibrating 4-head LightGBM out-of-vocabulary family (zero external pool)
    echo.py              Which confirmed rules are only echoes of a stronger one, or true only against the forecast
    exact.py             Exact search: one evidence number per day, exact test that flips whole days
    exact_more.py        Clock times and calendar days crossed with an earlier move
    exact_run.py         Entry points of the exact search behind scan, date and tradeable
  panel/
    unwind.py            Bayesian multi-day forced-unwind detector + vectorized LOO-direction reversion classifier
  data/
    documented_schedules.json   Known market-clock prior metadata
```

## 1. Canonical in-memory stream (`stream.py`)

Input tables (`DataFrame`, `.parquet`, or `.csv`) are standardized into an immutable-style `MarketStream` entirely in memory, no temporary parquet round-trips. All timestamp arithmetic uses explicit int64 UTC epoch seconds, ensuring identical behavior on both pandas 2.x (nanosecond default) and pandas 3.x (microsecond default).

- **Intraday bars (`5m`, `15m`, `60m`, `240m`):** placed on a 5-minute UTC grid of complete days (`288` slots/day) with local time-of-day indices precomputed for `UTC`, `America/New_York`, and `Europe/London` (including daylight saving transitions). Returns are coded only when the previous bar is exactly one native step earlier; missing bars drop out without imputation.
- **Daily or coarser bars (`>= 1d`):** kept natively on their bar index without expanding onto a 5-minute grid, using an adaptive minimum warm-up (`60` bars).
- **Share splits:** a jump of the close near a usual split ratio counts as a split only when the opening price already shows it, the range of the bar is normal and the volume fits. Then the ratio is taken out of the return of that bar, prices stay as they are, and the notes name it. Splits that miss one of these signs stay in. A reverse split (fewer shares, a higher price) has its own test, `reverse_size`: a rise of 2.5 times or more that the opening price already shows, with fewer traded shares than usual. A rise with at least the usual number of traded shares stays (only `--splits drop` takes it out too, when it is near a usual ratio). The ratio of a reverse split is an estimate. A table without open, high, low and volume cannot show this, so there only 7 to 1 and more is taken out.
- **Coverage:** the normal week of the market (which times of which weekday have bars) is learned from the table. The report counts the days and bars that are missing against it.

## 2. Causal baseline ladder & variance forecasting (`baseline/`)

For returns (`r`) and (when present) signed order flow (`f`), a ladder of past-only conditional Student-t models is fitted prequentially by calendar month. Each candidate is scored by its exact out-of-sample prequential code length (bits); the shortest code is selected as `B*`:

| Member | Structure |
|--------|-----------|
| `B0` | Unconditional Student-t |
| `B1MG` / `B1MGL` | Huber location regression on strictly past lags/means + EB-shrunk ToD×day-type scale + GARCH(1,1)-t |
| `B1MT` / `B1MTL` | Score-driven Beta-t-GARCH (TGAS) volatility; `L` adds longer return horizons |
| `B2C` / `B2CL` | Two-component (fast + slow) asymmetric Beta-t-GARCH (`B2C_ASYM`) capturing leverage and multi-scale volatility persistence; optional causal Parkinson OHLC range innovation (`+PK`) when selected by MDL |
| `B1HAR0` / `*0` | Parsimonious intercept-only and log-HAR-t members added to the daily-bar ladder alongside ridge-regularized slopes |

All models use analytical forward sensitivities compiled in Numba for fast, deterministic L-BFGS-B optimization, with shared Huber/seasonal caches across candidate members.

**Variance forecasting (`moment_variance`):** rather than relying solely on the raw Student-t variance `sigma^2 * nu/(nu-2)` (which can blow up as `nu -> 2`), the engine scales `sigma^2` by a strictly causal 30-day rolling empirical-Bayes factor of winsorized squared standardized residuals shrunk toward the theoretical Student-t ratio (`eb_winsor`), then propagates exact closed-form multi-step variance ratios `var_h_bp2`.

**One model with short and long memory (new in 1.4, `hx.py`, `intraday.py`).** The width of the next bar is a sum, with weights of zero or more, of: the average size of all past moves; running averages over short and long times; the size of past falls; and on intraday bars the usual size at this time of day and the traded volume against its norm. A Student-t tail is fitted together with the weights, again each month, on earlier bars only.

| Bars | Next bar | Many bars ahead |
|------|----------|-----------------|
| 5 and 15 minutes | average of the ladder member and the new model; the better past score gets the larger share (25% to 75%) | up to one hour: the same average; longer: the ladder member |
| 60 minutes to 4 hours | average of the new model and the 1.3 model, shares by past score | the same average |
| 1 day | new model | new model |

`EngineConfig(short_bar_forecast_member="", intraday_forecast_member="", daily_forecast_member="")` gives the 1.3 forecasts.

## 3. Program grammar & discovery (`discovery/`)

Each family enumerates readable, typed programs, screens them rapidly, refits top candidates exactly with prequential MAP updates, and charges a complexity penalty `1 + log2(family size)`:

| Family | Trigger / filter | Effect | Window |
|--------|------------------|--------|--------|
| `CLOCK-LOC` | Fixed clock slot (UTC, NY, or LON; all days or weekday/calendar masks) | Return location (`PRICE+`, `PRICE-`, `REVERSAL`) | 1–6 bars |
| `CLOCK-FLOC` | Same clocks on `K=6` Fourier-detrended flow residuals | Order-flow location | 1–6 bars |
| `CLOCK-RET` | Clock slot + sign of trailing return | Return or flow continuation/reversal | inside/after slot |
| `PERIODIC` | Cycle period `1h–48h` (without cycles that meet 12 times of day or fewer) | Return, volatility, or flow | 1–6 bars |
| `STATE-X` | Trailing return, 1-day high/low break, flow EMA, round price level, vol regime, MA gap, lagged shocks, own `x_` columns (with HAC screening + flow/vol/constant rivals) | Return, signed reversal, flow, or volatility | 3–72 bars |
| `DATED` | `FIRST_FRIDAY`, `LAST_BUSINESS_DAY`, or user-supplied `caldays` column | Return location **or volatility (`VOL`)** | 6–48 bars |
| `OOV` *(opt-in)* | Self-calibrating 4-head LightGBM (`loc`, `loc6`, `abs`, `flow`) distilled into top-K multi-block threshold rules (depth 1–2, optional sign feature) | Return, volatility, or flow | 1–24 bars |

### Null calibration & two-stage confirmation

- **Search (first 2/3 of window):** each family runs its full search on shifted/rotated null copies of the data (within-day rotations for clocks/cycles, 7–60 whole-day shifts for state/dated/clock-return, holiday-safe non-day-multiple shifts for episode confirmation). Sequential Besag-Clifford early stopping controls family-wise error at `alpha / n_families` (`0.01` total), with an exact full-draw fallback if a GPD tail fit becomes overly heavy-tailed (`shape > 0.30`).
- **Confirmation (unseen last 1/3):** every candidate accepted in the search is refitted on the unseen last third and must achieve: (1) positive confirmation gain, (2) confirmation null `p <= alpha / n_candidates`, and (3) positive gain in **both halves** of the confirmation third. Overlapping accepted programs (`> 50%` episode overlap) are deduplicated in descending gain order.
- **Echoes & return check (`discovery/echo.py`):** folds weaker shadow copies under their main rule and sets aside price rules that hold only against the forecast (details below).
- **Self-calibrating OOV (`--oov`):** fits its 4 LightGBM heads on residualized features (excluding own-volatility leakage for `abs`) over the first 2/3, distills multi-block threshold rules (`>= 2` blocks), evaluates them on the unseen last 1/3 with a 249-draw circular shift null (`alpha = 0.05/4`) and an episode-backed two-half gate check, requiring zero external reference pool and zero abstention.

**Exact search (new in 1.4; `exact=True` on 5- to 30-minute bars, always on from bars of one hour).** It asks more questions: clock times and calendar days crossed with an earlier move, extreme moves and first breaks. One rule gets one evidence number for each day. The test turns the sign of whole days at random, so trades of the same day do not count twice. The first two thirds of the days propose rules, and the last third confirms them. The budget for false claims (0.001) covers all candidates of all questions together.

### Echoes and rules that beat only the forecast (`echo.py`)

One strong pattern makes other statements true as well. After the confirmation, the rules are sorted by their strength on the unseen third. The effect of each main rule is taken out of the returns, with weights learned on earlier months only, and each weaker rule is asked again. A rule that keeps less than half of its strength is an `echo` and names its main rule. So is a rule that loses more than a quarter and has less than two standard errors left. A price rule must also hold in the returns themselves, not only in the error of the forecast; if not, it is set aside (`forecast_only`). Nothing is deleted from `accepted`. Order-flow rules have no such second check.

### Own columns (`leaks.py`, `repeat.py`)

Columns that start with `x_` enter every search as states (`STATE-X`); the exact search asks more questions about them. `hygiene` looks at the finished table: exact traces of a computation over all rows, and the shape of the link with later moves. `check_causal` runs the user's own function on shortened tables and on tables with changed later rows, and compares the common rows. With `side=` it also cuts other tables, each at its own publication time (`asof=` gives the time of day at which a daily row is used). The search with the k-th different set of own columns on the same prices needs p values that are k times as small; the list of tries is a local file.

## 4. Break dating (`discovery/dating.py`)

`api.date()` tests each accepted program (or, when `segment_selective=True`, clock rules discovered across a pre-declared grid of window sub-segments so transient rules active for only 15–50% of the window are not diluted away) using daily program gains. A CUSUM scan detects `starts`, `stops`, or `bursts`, calibrated by circular permutations (automatically switching to 5-day circular block permutations when `|lag-1 autocorrelation| > 0.15`) and outputs a 90% block-bootstrap confidence interval for the switch date. The p values are corrected for the number of dated rules (Holm). A `starts` or `stops` also needs a weaker side with at most half the strength of the stronger side; a smaller change is reported as `strength_changed`.

## 5. Hidden forced-seller panel detector (`panel/unwind.py`)

`api.scan_panel()` implements a two-stage detector on `(days, hours_per_day, assets)` return panels:

1. **Bayesian multi-day unwind vs single-hour shock (`window_gain`):** computes the exact marginal log-likelihood ratio across all multi-day trading schedules `{0, 0.5, 1}^n` against a single-hour cross-sectional shock, with strictly point-in-time cross-sectional residualization (`residualize_panel`) and Winsorization (`z_clip=6.0`).
2. **LOO-direction reversion classifier (`reversion_score`, `reversion_filter=True`):** projects the post-start residual path onto the window's holdings vector using leave-one-out inside the window to remove own-noise bias, then scores partial-reversion impact profiles (`rho > 0`, exponential and power-law decay, flat and U-shaped schedules) against permanent informed repricing (`rho = 0`). Since 1.4.1 each market is centred on the hours before the push, only the best window of a push is judged, and a quarter of the evidence averaged over many courses is added when it speaks for a return. Since 1.4.2 the push itself may be faint (down to -6 bits), but each bit below 0 asks for one more bit of return.

## 6. Synthetic market generator (`baseline/generator.py`)

`MTEGenV3` fits `B2C_ASYM` volatility dynamics with empirical-Bayes shrunk intraday seasonality and Student-t innovations, then simulates stationary realistic return paths preserving volatility clustering, heavy tails, leverage asymmetry, and intraday seasonality.

## 7. Test after costs (`tradeable.py`)

`tradeable()` takes the rules of a scan and trades them on days after the end of that scan. Entry follows the signal, and the profit uses each price move as it was. (The exact search cuts moves at 50% in one bar, so that one wild bar cannot make a rule.) For rules of the exact search, `big_move_trades` counts the trades that hold such a move; other rules have no such count. Your round-trip cost is taken off each trade, and for the 95% interval the profit of each trade is split over the trading days on which it is open, and random blocks of days are drawn again (stationary bootstrap; the mean block is half the cube root of the number of days, `blocks.py`). A single trade, or trades on fewer than two days, give no interval and the answer UNDETERMINED. TRADEABLE needs an interval above zero; exact rules must also still earn when the entry is one bar later. Without new days the answer is NOT ASSESSED. The engine tests single patterns. It does not build a portfolio.

With `plan_years` the rule must also beat a limit for repeated checks: score of the mean above `2.23 x sqrt(planned years / years so far)`, a sequential test in the way of O'Brien and Fleming. It holds when the test keeps its first day and grows.
