# Market Theory Engine

[![Python](https://img.shields.io/badge/python-3.10%2B-1f6f8b)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE)
[![Version](https://img.shields.io/badge/version-1.2.3-8b5a2b)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/pyproject.toml)

**Find the market patterns that survive a fair test. Every loss published.**

Market Theory Engine (MTE) searches 5-minute price bars for small, readable patterns: a clock time, a flow
threshold, a repeating cycle, a state. It keeps a pattern only if it beats scrambled copies of the same data and
still holds on the part of the data the search never saw. It also gives a past-only forecast of each bar's return
distribution.

![MTE hero card](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/hero-card-1280x640.png)

**[Quick start](#quick-start) · [All 15 comparisons](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md) · [Where it loses](#where-it-fails) · [How it works](#how-it-works) · [Check it yourself](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md)**

- **0 of 500 pure-noise datasets:** no pattern claimed (95% upper bound 0.76%). On 1,060 noise datasets with a
  realistic background (volatility clusters, an intraday pattern, and in about 40% an intraday order-flow
  pattern, but nothing planted): **33 of 1,060 = 3.1%** (95% interval 2.2-4.3%).
- **Best return-distribution forecast (log score) in 71 of 72 market-years** against GARCH-t, HAR and a LightGBM
  quantile model (15 real markets: FX, gold, Nasdaq futures, the S&P 500 ETF and nine crypto perpetuals,
  2010-2023; its advantage is above zero with 95% confidence in all 15 markets).
- **Better return forecast (log score) in 435 of 435 US hourly stock-years** than an LSTM and a TCN (40 large caps,
  2005-2015), and in 10 of 10 one-year stocks against zero-shot TimesFM 2.5.
- **Published loss - volatility (QLIKE):** best in 30 of 72 market-years; LightGBM is best in 35. More losses:
  [unknown pattern types, scheduled releases, break dating, the forced seller](#where-it-fails).

```bash
pip install market-theory-engine
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01     # download, test, print the verdicts, draw the card
```

Benchmark results are run by the author; [check the engine yourself](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md). Research software, not
investment advice.

## Benchmarks vs competitors

![Overview](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/01_overview.jpg)

Fifteen comparisons, fixed in advance. Verdicts are the ones printed on the scorecard card
([`docs/figures/14_scorecard.jpg`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/14_scorecard.jpg)).

| # | Comparison | Engine | Best rival | Verdict |
|---|------------|--------|------------|---------|
| 1 | Return forecast, real 5-minute data (72 stream-years) | best in 71 / 72 | GARCH-t, HAR, LightGBM | **win** |
| 2 | Hourly US stocks vs deep models (40 stocks, 435 stock-years) | better return forecast in 435 / 435 stock-years vs LSTM and TCN; 10 / 10 vs TimesFM | LSTM, TCN, TimesFM 2.5 | **win** |
| 3 | Other bar sizes (15m, 60m, 240m; 15 streams) | on par: 72/72, 71/72, 64/67 best | GARCH-t, HAR, LightGBM | **on par** (daily loses) |
| 4 | Return path after scheduled releases (CRPS, lower is better) | 11.77 | GARCH with event terms 12.12, LightGBM quantile 12.92, event climatology 13.29 | **mixed** (its 90% interval covers only 69%) |
| 5 | Volatility forecast (QLIKE, 72 stream-years) | best in 30 / 72 | LightGBM 35 / 72 | **loses** |
| 6 | Return forecast on fresh synthetic worlds (four sets, bits per bar) | 0.087 | GARCH-t 0.092, LightGBM 0.093 | **slightly behind** |
| 7 | Discovery, two-year synthetic worlds | 18 of 66 planted | event study 6, LASSO 7 | **win** |
| 8 | False claims on pure noise (500 worlds); realistic-background noise (1,060 worlds) | 0; 33 (3.1%) | — | **win** on pure noise |
| 9 | Blind two-year worlds (final vs previous system) | 9 of 51 vs 2 of 51 | previous system | **win** |
| 10 | Mechanisms outside its vocabulary (sealed, 117 identifiable) | 2 default; 54 with opt-in OOV v1.2, false claims 5% on noise, 0 of 241 on an unseen generator | LightGBM 70, but false claims 77% on noise, 100% on the unseen generator | **mixed** (lower recall, far fewer false claims) |
| 11 | Known release-day volatility jumps (employment, retail sales, FOMC; 5 streams each) | 0 of 5 for each, with no calendar | event study given the calendar: 4, 2 and 4 of 5 | **loses** (rerun with the calendar running) |
| 12 | Known clock-time effects (London fix, open, quarter-hour) | already priced in the forecast | — | **priced** |
| 13 | Dating a start or stop (23 break worlds) | 0 of 23 | PELT 0, BOCPD 0 | **loses** (no method) |
| 14 | Hidden forced seller (1,200 panels) | power 0.80 at 3.3% alarms | chi-square 0.93 at 2.7% | **mixed** (19% vs 100% false calls on repricing) |
| 15 | Explanations recur across streams | 1 of 9 recur; 10 / 10 stable | — | **mixed** |

Full tables, exact numbers and the chart for every comparison: [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md).

### The three results that matter

![The real markets](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/02_real_markets.jpg)

**Return forecast on real 5-minute data.** 15 markets: FX, gold, Nasdaq futures, the S&P 500 ETF and nine crypto
perpetuals, 2010 to 2023. The score D is the log-score gain over a forecast that ignores time and history, in
bits per bar (higher is better). The engine is best in 71 of 72 market-years; in the chart the thin bar is the
best of GARCH-t, HAR and LightGBM, and the engine's lead has a 95% interval above zero on all 15 markets. On the
bars around scheduled releases it is best in 61 of 72. It does **not** win on volatility (QLIKE score): 30 of 72.

![The deep rivals](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/03_deep_rivals.jpg)

**Hourly US stocks against deep models.** 40 large caps, 2005 to 2015. The engine gives the best return
forecast on all 40 stocks against a canonical LSTM and a TCN, with 95% intervals above zero on every stock, and
10 of 10 one-year stocks against zero-shot TimesFM 2.5.

**Discovery.** In two-year synthetic worlds with planted mechanisms the engine finds 18 of 66, against 6 for an
event study and 7 for LASSO at the same false-claim rate. On 500 pure-noise worlds it reports nothing (95% upper
bound 0.76%); on 1,060 noise worlds with a realistic background it reports a mechanism in 3.1%. On 64 fresh, sealed worlds it found 9 of 51 identifiable mechanisms (the previous version: 2), with
no claim on the 12 worlds that had no mechanism.

### Where it fails

- **Outside its vocabulary** ([card 10](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/10_unknown_kinds.jpg)): with 12 mechanism types the engine
  has no fixed program for, the default engine recovers 2 mechanisms. The opt-in out-of-vocabulary family finds
  54 of 117 on fresh sealed worlds, against LightGBM 70 (paired McNemar p = 0.004) and the previous gate 61. The
  loss is in mechanisms that act through order-flow persistence (meta-orders, queue depletion, volume
  algorithms): inside one world they look like a background with more persistent flow. The previous gate and
  LightGBM got their higher recall from thresholds calibrated on the benchmark's own generator; on noise from
  other generators they claim a mechanism in 72-100% of worlds, v1.2 in 0-5%.
- **Known scheduled releases** ([card 11](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/11_known_effects.jpg)): without a release calendar, and
  without a volatility term for dated days, it found none of the release-day volatility jumps (employment,
  retail sales, FOMC) on 5 streams; an event study that was given the calendar found 4, 2 and 4 of 5. Clock-time
  volatility (London fix, London open, quarter-hours) is already part of its background model, so it is priced
  rather than reported as a finding. A rerun with the calendar is pre-registered and not part of this release.
- **Forced seller** ([card 12](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/12_forced_seller.jpg)): with alarms calibrated to 1% on panels
  without a seller (3.3% achieved), it detects a strong hidden forced seller 80% of the time against 93% for
  chi-square, but flags only 19% of ordinary repricing as a seller against 100% for chi-square. A specificity
  setting moves it along a curve from almost no false calls to higher power.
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

There is no npm package: the engine runs on NumPy, SciPy and Numba, so it needs Python 3.10 or newer.
Dependencies (installed automatically): numpy, pandas, scipy, pyarrow, numba, lightgbm, matplotlib (for the
verdict card). Numba compiles a few small functions on first use, which takes a few seconds once.

For the MCP server (use the engine from Claude, Cursor or another AI assistant), add the `mcp` extra:

```bash
pip install "market-theory-engine[mcp]"
```

Check the install:

```bash
mte --version
```

## Quick start

### One command: `mte check`

`mte check` downloads 5-minute bars from the Binance public data archive (free, no key; Binance's own data terms
apply), runs the scan and the forecast, prints each passed pattern as a plain-English sentence and saves a JSON
result and a verdict card (PNG) to share.

```bash
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01     # USD-M perpetual, a fixed window
mte check ETHUSDT --market spot --days 120                # the most recent 120 days of spot data
mte check my_bars.parquet                                 # your own data (columns: see Input data below)
```

The first command prints (real output, 1.2.3, about one minute on one core):

```text
Market Theory Engine 1.2.3 - BTCUSDT_um_2022-10-01_2023-01-01
window: 2022-10-01 00:00:00+00:00 .. 2022-12-31 23:55:00+00:00  (92 days, 26,496 bars)
search on the first two thirds, check on the unseen last third (from 2022-12-01 00:00:00+00:00)

NOT SHOWN: no pattern in the engine's vocabulary passed in this window.
  (That is not proof of no pattern: the engine misses many; see 'Where it fails' in the README.)

forecast: 20,736 bars, mean sigma 7.2 bp, median dof 4.8 (past-only Student-t)
```

**PASSED** means: unlikely to be chance in this window, and it held on the unseen last third. It does not mean the
pattern will continue. **NOT SHOWN** means nothing in the engine's vocabulary passed; it is not proof that no
pattern exists. Symbol mode uses 180 days unless you give `--start` or `--days`; a check takes about 1 minute for
3 months and longer for longer windows, or when a pattern passes (its null tests then run in full). Results go to
`mte_check_out/` (`-o` to change, `--no-card` to skip the PNG). Stocks, FX and other markets: pass your own file.

### From an AI assistant (MCP)

With the `mcp` extra installed, `mte-mcp` is a Model Context Protocol server with four tools: `mte_check`,
`mte_check_file`, `mte_forecast` and `mte_scorecard` (the published numbers, with the losses). An assistant or
agent can then make a pattern pass a fair test before it acts on it.

```bash
claude mcp add mte -- mte-mcp                                   # Claude Code
```

Claude Desktop, Cursor and other MCP clients: add `{"mcpServers": {"mte": {"command": "mte-mcp"}}}` to the
client's MCP configuration.

### Python

```python
import market_theory_engine as mte

# Discover mechanisms in the most recent 730 days of bars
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

`scan` returns a dict. The main keys: `accepted` (the confirmed programs; print them with `describe()`),
`families` (what each family searched and decided), `S2_confirm` (the confirmation log), `B_star` (the chosen
background model per factor), `search_end` (where the search part ends), `world_meta` (data span, bar count, bar
size) and `finding` (a one-line summary). `forecast` returns a DataFrame with one row per bar that has a
forecast: `ts`, `mu_bp` (location), `sigma_bp` (Student-t scale), `dof` (degrees of freedom) and `var_bp2`
(variance); returns are in basis points.

`scan` keeps the most recent `days` calendar days (default 730, the design span; at least 60 are needed). It
searches the first two thirds of that window and re-tests every candidate on the last third. A two-year 5-minute
series takes minutes on one CPU core; it takes longer when a candidate is close to significance, because its
null test then runs in full.

### Input data

A pandas DataFrame, or a parquet or CSV file, with one row per bar:

| column | required | meaning |
|--------|----------|---------|
| `ts` | yes | bar start time in UTC, on a 5-minute mark (also accepted: `timestamp`, `time`, `datetime`, `date`) |
| `close` | yes | last price of the bar |
| `ret` | no | simple return from the previous bar's close, as a fraction; computed from `close` if missing |
| `flow` | no | signed order flow, for example `(2 * taker_buy_volume - volume) / volume`; without it the engine uses a returns-only background and skips the two flow families |
| `volume` | no | traded volume; used only by the opt-in out-of-vocabulary family |
| `oi` | no | open interest; used only by the opt-in out-of-vocabulary family |
| `caldays` | no | 0/1 flag per bar that marks your own calendar dates (for example release days) for the DATED family |

**Bar size.** 5-minute bars are recommended: the discovery benchmarks, the clock programs and the out-of-vocabulary
family are built for them (that family makes no claim on other bar sizes). Bars that are a multiple of 5 minutes
also work (15 minutes, 1 hour, 4 hours, 1 day): the forecast was on par with 5-minute bars from 15 to 240 minutes
and clearly weaker on daily bars (card 4). Finer bars, such as 1-minute bars, must be resampled to 5 minutes first;
the engine refuses them with a message, and also refuses timestamps that are not on 5-minute marks. Missing bars
are fine: a return is used only when the previous bar exists.

## How it works

```mermaid
flowchart TD
    A["Your bars: ts, close; optional flow, volume, oi, caldays"] --> B["Time grid: complete UTC days on a 5-minute grid, monthly blocks"]
    B --> C["Background model B*: shortest code among 6 candidates, for returns and for flow"]
    C --> H["forecast(): Student-t location, scale and tails for every bar"]
    C --> D["Search the first 2/3: clock, flow-at-clock, signed clock, clock-return, cycle, state and dated programs"]
    D --> E["Null tests: rerun the search on shifted or rotated copies of the same data"]
    E --> F["Confirm on the last 1/3: gain above zero, null test passed, gain above zero in both halves"]
    F --> G["Drop duplicates, report accepted programs; describe() prints each one"]
    C -.->|"scan(oov=True)"| O["Out-of-vocabulary family: LightGBM proposals, background-matched gate"]
    O -.-> G
```

1. **Time grid.** The bars are placed on a 5-minute UTC grid of complete days (an incomplete last day is dropped).
   Coarser bars sit on their own slots, and a return counts only when the previous bar is exactly one bar
   earlier, so gaps never create returns. Calendar months are the blocks: every parameter used in a month is
   fitted on earlier months only. The first 20 days are warm-up and are not scored.
2. **Background model (B\*).** Order flow and returns are modelled as two "factors": flow first, then the return
   given the same bar's flow. For each factor there are two candidate models, `B1MT` and `B1MTL`. Both have a
   robust (Huber) location equation on past returns and flow (recent lags and averages over 1 hour to 7 days), a
   volatility profile by time of day and day type (weekday, Saturday, Sunday), a score-driven Student-t GARCH
   volatility and Student-t tails; `B1MTL` adds longer return averages. Each is fitted with its time-of-day
   profile in UTC, New York or London local time (daylight saving included), so there are 6 candidates. The one
   that encodes the data in the fewest bits, using past-only predictions, is `B*`. Its standardised residual
   (what `B*` cannot explain) is what the search looks at. Without a `flow` column only the return factor is
   modelled, without flow terms.
3. **Program families.** Each family is a small typed grammar of readable programs:
   - `CLOCK-LOC`: at a fixed time of day, on all days or on a set of weekdays, the price moves up or down,
     reverses, or its volatility changes for the next 1 to 6 bars.
   - `CLOCK-FLOC`: the same, on order flow.
   - `CLOCK-SIGNED`: at a fixed time, the price keeps moving in the direction of that window's opening flow or
     return.
   - `CLOCK-RET`: at a fixed time, flow or price follow the sign of the trailing 6-hour or 1-day return.
   - `PERIODIC`: a cycle of 1 to 48 hours that is not a fraction of a day.
   - `STATE-X`: when a past-only state crosses a threshold, the next bars change. States: the trailing return
     over 1, 3 or 6 hours or 1, 3 or 5 days, a new 1-day high or low, moving averages of flow, the distance to a
     round price level, the volatility regime, and the previous bar's flow or return shock.
   - `DATED`: an effect at a clock time on named dates (first Friday or last business day of the month, or your
     own `caldays` flag).
   - `FLOW-STATE`: thresholds on drawdown, accumulated flow or realised volatility. It is searched, but it has no
     confirmation test yet, so `scan` never reports it.
4. **Scoring.** A program's score is the number of bits it saves over `B*`, minus a structure charge of
   1 + log2(number of programs in its family): a family with more possible programs must save more. A fast
   approximation scores every program, and the best ones are refitted exactly with past-only coefficients.
5. **Null tests.** Each family is re-run on copies of the same data in which its link is broken but everything
   else is kept: clock and signed-clock families with the time of day rotated within each day; cycles on rotated
   residuals; state and clock-return programs with their trigger series shifted by 7 to 60 whole days; dated
   programs with the date set moved by 7 to 60 days. Because the whole search is re-run each time, the luck of
   searching many programs is priced in. The overall level is 1% per series, split equally over the families,
   and the null draws stop early once a candidate clearly cannot pass.
6. **Confirmation.** The search uses only the first two thirds of the window. Each candidate is then re-tested
   on the last third: its gain there must be above zero, its null test there must pass at 1% divided by the
   number of candidates, and its gain must be above zero in both halves of that third. `CLOCK-SIGNED` is the one
   exception: it is searched on the whole window with its own null test, and must then also be above zero in
   both halves of the last third. Of two programs whose episodes overlap by more than half, only the stronger is
   kept.
7. **Forecast.** `forecast()` returns `B*`'s Student-t distribution for every bar: location, scale and degrees
   of freedom (returns in basis points). Each bar's forecast uses earlier bars only.
8. **Out-of-vocabulary family (opt-in).** For mechanisms the grammar cannot express. Three LightGBM models
   predict the next return, its size and the next flow from 56 generic features (fitted on the first two thirds
   of the window). The bars where a model predicts most extremely are turned into one readable rule (a feature
   above or below a threshold, then an effect for 1 to 24 bars). The gate asks whether this series is more
   predictable than pure-noise series with the same background properties (volatility clustering, leverage,
   volume and flow links, flow persistence, intraday profile): it takes the 25 most similar of 402 noise series
   from three generators and sets a 5% threshold from them. It makes no claim when the background is unlike
   all of them, or when the bars are not 5-minute bars. Programs that repeat a frozen program are dropped.

More detail on the modules and the math: [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md).

## Documentation

- [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md): all 15 comparisons with exact numbers, definitions and links to
  the 14 chart cards.
- [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md): pipeline, program grammar, null tests, module map.
- [`docs/REPRODUCE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md): four checks anyone can run on the engine.
- [`docs/figures/`](https://github.com/MomenAhmed05/market-theory-engine/tree/main/docs/figures): the 14 benchmark cards (JPEG).
- [`examples/quickstart.py`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/examples/quickstart.py): a self-contained example on generated 5-minute bars.

## Contributing

Issues and pull requests are welcome. Use `ruff` for style (`ruff check .`) and run the tests with `pytest`.
The engine is deterministic given the same input data; include the data span and `--days` with any report.

## Changelog

- **1.2.3**: `mte check` (one command from a Binance symbol or your own file to plain-English verdicts and a
  verdict card) and an MCP server (`mte-mcp`, extra `[mcp]`). The engine code is unchanged, so every benchmark
  number above still applies.
- **1.2.2**: fix for a confirm-stage error (`KeyError 'ABSF1'`); realistic-background noise result added.
- **1.2.1**: returns-only data works; input checks for bar size; scan uses the whole window.

## License

MIT. See [LICENSE](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE). This software is research code and is provided "as is", without warranty of any
kind, including any warranty of fitness for trading.
