# Market Theory Engine

[![Python](https://img.shields.io/badge/python-3.10%2B-1f6f8b)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE)
[![Version](https://img.shields.io/badge/version-1.2.0-8b5a2b)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/pyproject.toml)

**Finds small readable programs in 5-minute market data, tests each one against nulls built from the same data,
and forecasts the return density with what it keeps.**

Market Theory Engine (MTE) searches one market series for small, readable programs: a clock time, a flow threshold, a
day-of-week pattern, a state crossing, a dated calendar. Each candidate is scored by how many bits it saves on
the data, then tested against a null built from the same data. Only programs that survive out of sample are
reported. Underneath the search sits a prequential Student-t volatility model that also serves as the forecast.

- **Readable findings.** Each accepted program is a short sentence: which input, which threshold, which effect,
  how long. No opaque feature importances.
- **Calibrated silence.** On 500 pure-noise worlds the default engine claimed nothing (0 of 500). False claims
  are the costliest error, so the bar is set high; the opt-in out-of-vocabulary family is not covered by that
  result (see below).
- **Strong density forecast.** On real 5-minute data the engine had the best return forecast in 71 of 72
  market-years against GARCH-t, HAR and a LightGBM quantile model, and beat an LSTM, a TCN and TimesFM on every
  stock.
- **Opt-in learned proposals with a background-matched gate.** For mechanisms outside the fixed grammar, a
  gradient-boosted proposer is distilled into one readable feature-tail rule. Its gate (v1.2) compares each
  world with the 25 most similar pure-background worlds of a 402-world, three-generator pool, and abstains when
  the background is unlike any of them. Sealed test: 54 of 117 mechanisms found (LightGBM 70), with false claims
  on 5% of noise worlds and 0 of 241 worlds of a generator never used in development, where LightGBM and the
  previous gate claim something in 77% and 100%. Off by default; `oov=True` / `--oov`.
- **Honest failures.** It still lags LightGBM outside its vocabulary, misses scheduled release-day effects
  unless given the calendar, and cannot date the start or stop of a mechanism. All losses are in the scorecard
  below.

## Benchmarks vs competitors

![Overview](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/01_overview.jpg)

Fifteen comparisons, fixed in advance. Verdicts are the ones printed on the scorecard card
([`docs/figures/14_scorecard.jpg`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/14_scorecard.jpg)).

| # | Comparison | Engine | Best rival | Verdict |
|---|------------|--------|------------|---------|
| 1 | Return forecast, real 5-minute data (72 stream-years) | best in 71 / 72 | GARCH-t, HAR, LightGBM | **win** |
| 2 | Hourly US stocks vs deep models (40 stocks, 435 stock-years) | best in 435 / 435 vs LSTM and TCN; 10 / 10 vs TimesFM | LSTM, TCN, TimesFM 2.5 | **win** |
| 3 | Other bar sizes (15m, 60m, 240m; 15 streams) | on par: 72/72, 71/72, 64/67 best | GARCH-t, HAR, LightGBM | **on par** (daily loses) |
| 4 | Path around scheduled releases | CRPS 11.77 | GARCH-EV 12.12, LightGBM-Q 12.92, CLIM-EV 13.29 | **mixed** (69% coverage vs 90%) |
| 5 | Volatility forecast (QLIKE, 72 stream-years) | best in 30 / 72 | LightGBM 35 / 72 | **loses** |
| 6 | Fresh synthetic worlds (four sets) | D 0.087 | GARCH-t 0.092, LightGBM 0.093 | **slightly behind** |
| 7 | Discovery, two-year synthetic worlds | 18 of 66 planted | event study 6, LASSO 7 | **win** |
| 8 | False claims on pure noise (500 worlds) | 0 | — | **win** |
| 9 | Blind two-year worlds (final vs previous system) | 9 of 51 vs 2 of 51 | previous system | **win** |
| 10 | Mechanisms outside its vocabulary (sealed, 117 identifiable) | 2 default; 54 with opt-in OOV v1.2, false claims 5% on noise, 0 of 241 on an unseen generator | LightGBM 70, but false claims 77% on noise, 100% on the unseen generator | **mixed** (lower recall, far fewer false claims) |
| 11 | Known release-day effects, blind | 0 of 5 | event study (given the calendar): 5 of 5 | **loses** (v2 running) |
| 12 | Known clock-time effects (London fix, open, quarter-hour) | already priced in the forecast | — | **priced** |
| 13 | Dating a start or stop (23 break worlds) | 0 of 23 | PELT 0, BOCPD 0 | **loses** (no method) |
| 14 | Hidden forced seller (1,200 panels) | power 0.80 at 3.3% alarms | chi-square 0.93 at 2.7% | **mixed** (19% vs 100% false calls on repricing) |
| 15 | Explanations recur across streams | 1 of 9 recur; 10 / 10 stable | — | **mixed** |

Full tables, exact numbers and the chart for every comparison: [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md).

### The three results that matter

![The real markets](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/02_real_markets.jpg)

**Density forecast on real 5-minute data.** 15 markets: FX, gold, Nasdaq futures, S&P 500, ten crypto
perpetuals, 2010 to 2023. D is the log-score gain over an unconditional Student-t, in bits per bar. The engine
is best in 71 of 72 market-years. The thin bar is the best of GARCH-t, HAR and LightGBM. Lead 95% interval above
zero on all 15 markets. It also has the best score on event bars in 61 of 72 market-years. It does **not** win
on volatility (QLIKE): 30 of 72.

![The deep rivals](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/03_deep_rivals.jpg)

**Hourly US stocks against deep models.** 40 large caps, 2005 to 2015. The engine gives the best return
forecast on all 40 stocks against a canonical LSTM and a TCN, with 95% intervals above zero on every stock, and
10 of 10 one-year stocks against zero-shot TimesFM 2.5.

**Discovery.** Two-year synthetic worlds with planted mechanisms: the engine finds 18 of 66, about three times
the event study (6) and LASSO (7) at a matched false-claim rate. On 500 pure-noise worlds it claims nothing
(Wilson 95% upper bound 0.76%). A blind replication on 64 fresh worlds improved the previous system from 2 to 9
of 51 identifiable mechanisms with zero false claims on 12 control worlds.

### Where it fails

- **Outside its vocabulary** ([card 10](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/10_unknown_kinds.jpg)): with 12 mechanism types the engine
  has no fixed program for, the default engine recovers 2 mechanisms. The opt-in out-of-vocabulary family finds
  54 of 117 on fresh sealed worlds, against LightGBM 70 (paired McNemar p = 0.004) and the previous gate 61. The
  loss is in mechanisms that act through order-flow persistence (meta-orders, queue depletion, volume
  algorithms): inside one world they look like a background with more persistent flow. The previous gate and
  LightGBM got their higher recall from thresholds calibrated on the benchmark's own generator; on noise from
  other generators they claim a mechanism in 72-100% of worlds, v1.2 in 0-5%.
- **Known scheduled releases** ([card 11](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/11_known_effects.jpg)): with no calendar and no volatility
  term for dated days, it finds 0 of 5 documented release-day volatility jumps that an event study given the
  calendar finds. Clock-time volatility (London fix, London open, quarter-hours) is already part of its
  background model and is priced, not reported as a separate finding. A rerun with the calendar and a dated
  volatility term is a separately pre-registered change and is not part of this release.
- **Forced seller** ([card 12](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/12_forced_seller.jpg)): at 1% false alarms it detects a hidden
  forced seller 71% of the time against 93% for chi-square, but calls only 27% of ordinary repricing a seller
  against 100% for chi-square. Its operating curve can be set anywhere from "almost no false calls" to higher
  power (a user setting).
- **Break dating** ([card 13](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/13_dates_and_repeats.jpg)): no method dates starts or stops within 10
  days (engine 0/23, PELT 0/23, BOCPD 0/23). The engine notices a program on 20 of 23 break worlds, but cannot
  say when it began.

## Install

MTE is a Python library (`import market_theory_engine`) with a command-line tool (`mte`), published on PyPI:

```bash
pip install market-theory-engine          # library + CLI
pipx install market-theory-engine         # CLI only, in its own isolated environment
uv pip install market-theory-engine       # with uv
```

Latest development version, or a local clone for development:

```bash
pip install "git+https://github.com/MomenAhmed05/market-theory-engine"
git clone https://github.com/MomenAhmed05/market-theory-engine && cd market-theory-engine
pip install -e ".[dev]"
```

There is no npm package: the engine runs on NumPy, SciPy and Numba, so it needs Python. Python 3.10 or newer. Dependencies: numpy, pandas, scipy, pyarrow, numba. The `numba` JIT compiles a few small
kernels on first use (a few seconds).

Check the install:

```bash
mte --version
```

## Quick start

```python
import market_theory_engine as mte

# Discover mechanisms on the most recent 730 days of 5-minute bars
findings = mte.scan("bars.parquet")
for item in findings["accepted"]:
    print(item["family"], "-", mte.describe(item))

# Per-bar conditional Student-t density forecast
fc = mte.forecast("bars.parquet")
print(fc.head())
#   ts (UTC)   mu_bp   sigma_bp   dof   var_bp2
```

The same from the command line:

```bash
mte scan bars.parquet                 # prints a summary; writes bars_findings.json
mte forecast bars.parquet             # writes bars_forecast.parquet
mte scan bars.parquet --oov           # also run the opt-in out-of-vocabulary family (background-matched gate)
mte scan bars.parquet --days 500 -o out.json
```

`scan` returns a dict with `accepted` (the confirmed programs), `families` (per-family records),
`S2_confirm` (the confirmation log), `baseline` (the selected baseline member) and `world_meta`.
`forecast` returns one row per scored bar: `ts`, `mu_bp` (location), `sigma_bp` (Student-t scale), `dof`
(degrees of freedom) and `var_bp2` (implied variance), all returns in basis points.

`scan` keeps the most recent `days` calendar days (default 730, the design span). It runs the search on the
first two thirds and confirms every candidate on the last third. A single 2-year stream takes from a few
minutes to about an hour on one CPU core depending on how many families are active; the null tests dominate the
cost.

### Input data

Any parquet or CSV table with one row per 5-minute bar (missing bars allowed):

| column | required | meaning |
|--------|----------|---------|
| `ts` | yes | bar time, UTC (aliases: `timestamp`, `time`, `datetime`, `date`) |
| `close` | yes | last price |
| `ret` | no | simple close-to-close return, fraction; derived from `close` when absent |
| `flow` | no | signed order flow (perpetuals: `(2 * taker_buy - volume) / volume`); missing allowed |
| `volume` | no | base volume |
| `oi` | no | open interest |
| `cal_<NAME>` | no | 0/1 date flags per bar for calendar-conditioned programs |

Pass a pandas DataFrame directly instead of a path when the data is already loaded.

## How it works

```mermaid
flowchart TD
    A["5-minute bars: return, flow, open interest"] --> B["World grid: complete UTC days, monthly blocks"]
    B --> C["Baseline ladder B0, B1, B1L, B1W: pick B* by code length"]
    C --> D["Search: clock, flow-state, periodic, state, dated and clock-return programs"]
    D --> E["Null calibration: rotations and day shifts give the bar tau"]
    E --> F["Confirm: search first 2/3, every candidate retested on the last 1/3"]
    F --> G["Findings: accepted programs plus the top candidates"]
    C --> H["Forecast: per-bar Student-t location, scale and degrees of freedom"]
```

1. **One baseline ladder.** For returns and for flow separately the engine fits a small ladder of past-only
   models: an iid Student-t (`B0`), a location model with flow lags and a time-of-day scale plus GARCH-t
   (`B1`), the same with weekday/weekend seasonality (`B1W`), and their combinations. The member with the
   shortest code length wins. That member is `B*` and its standardised residual is the search field.
2. **Typed programs.** A candidate says which input it uses (return, absolute return, flow, price), which
   filter (a clock time, a day of week, a threshold crossing, a periodic cycle, a named calendar date), the
   effect (location up or down, volatility scale) and the response window. Every legal program is enumerated
   and screened with a fast score, then the best few are refitted exactly.
3. **Nulls that follow the search.** Each family has its own null: the residual is rotated within each day for
   clocks, the trigger series is shifted by whole days for state and threshold programs, the calendar flag is
   rolled by whole days for dated programs. The whole search runs again on each null draw, so the search's own
   maximum is calibrated, not a single fixed program.
4. **Two-stage confirmation.** The engine searches the first two thirds of the window and confirms each
   candidate on the last third with an independent null test. Confirmed programs need a positive gain and a
   small p-value. Noisy duplicates are removed. Each confirmed program's coefficients are always fitted on
   earlier blocks only, so the reported gain is out of sample.
5. **Forecast.** The baseline model produces a Student-t density for every bar (location in basis points,
   scale in basis points, degrees of freedom). It is prequential: bar t uses only bars before t.
6. **Out-of-vocabulary family (opt-in).** Three gradient-boosted heads on a generic feature matrix predict the
   next return, its magnitude and flow (fit on the first two thirds of the window). A head's extreme-prediction
   bars are distilled into one readable feature-tail program (feature, side, threshold, kernel, window). The
   gate asks whether this world is more predictable than pure-background worlds with the same background
   properties (volatility clustering, leverage, volume and flow links, flow persistence, intraday profile):
   it takes the 25 most similar of 402 pool worlds from three generators and sets a 5% threshold from them; a
   background unlike the pool gets no claim. Programs that duplicate a frozen program are dropped.

More detail on the modules and the math: [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md).

## Documentation

- [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md): all 15 comparisons with exact numbers, definitions and links to
  the 14 chart cards.
- [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md): pipeline, program grammar, null tests, module map.
- [`docs/figures/`](https://github.com/MomenAhmed05/market-theory-engine/tree/main/docs/figures): the 14 benchmark cards (JPEG).
- [`examples/quickstart.py`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/examples/quickstart.py): a self-contained example on generated 5-minute bars.

## Contributing

Issues and pull requests are welcome. Use `ruff` for style (`ruff check .`) and run the tests with `pytest`.
The engine is deterministic given the same input data; include the data span and `--days` with any report.

## License

MIT. See [LICENSE](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE). This software is research code and is provided "as is", without warranty of any
kind, including any warranty of fitness for trading.
