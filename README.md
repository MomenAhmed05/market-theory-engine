# Market Theory Engine

[![Python](https://img.shields.io/badge/python-3.10%2B-1f6f8b)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE)
[![Version](https://img.shields.io/badge/version-1.5.1-2dd4bf)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/pyproject.toml)

**Find the market patterns that survive a fair test. Date when they start or stop.**

Market Theory Engine (MTE) is an open-source Python library and CLI for 5-minute to daily financial bars. It produces past-only Student-t return density and multi-step variance forecasts (`forecast()`), searches for small readable mechanisms (clock times, calendar releases, cycles, state thresholds, and opt-in out-of-vocabulary rules) that beat scrambled copies and hold on the unseen last third (`scan()`), and dates when a mechanism switches on, switches off, or bursts with permutation p-values and 90% confidence intervals (`date()`).

It also detects multi-day forced unwinds in cross-sectional return panels while rejecting ordinary permanent repricing (`scan_panel()`), checks whether discovered patterns survive round-trip trading costs strictly on fresh holdout bars (`tradeable()`), and simulates synthetic intraday or hourly return paths calibrated to a market's asymmetric volatility, tails, and seasonality (`MTEGenV3`).

![MTE hero card](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/hero-card-1280x640.png)

**[Quick start](#quick-start) · [All 15 comparisons](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md) · [Where it loses](#where-it-fails) · [How it works](#how-it-works) · [Check it yourself](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md)**

```bash
pip install market-theory-engine
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01     # download, test, print verdicts, draw card
```

Benchmark results are run by the author under pre-specified rules; [check the engine yourself](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md). Research software, not investment advice. Note: the GARCH-t and HAR rivals in the 1.3.0 benchmarks were configured too weakly; all numbers below use repaired rivals ([details](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md#correction-of-the-130-benchmarks)).

## Benchmarks vs competitors (v1.5)

![Overview](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/01_overview.jpg)

15 comparisons. Forecasts and the raw closed-exam search are unchanged from v1.4 ("same as v1.3" means v1.4 and v1.5 left that part unchanged); break dating and echo folding reflect v1.5.0. Verdicts match the scorecard ([`docs/figures/15_scorecard.jpg`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/15_scorecard.jpg)).

| Card | Comparison | Engine (v1.5) | v1.3 or best rival | Verdict |
|---|------------|-----------------|------------|---------|
| 2 | Return forecast, 5-minute bars (72 market-years) | best in **72 / 72**, proven on 15 of 15 markets | GARCH-t, HAR, LightGBM 0 / 72; v1.3 also 72 / 72 | **win** (higher score than v1.3 on 15 of 15 markets) |
| 6 | Volatility forecast, 5-minute bars | best in **68 / 72** | GARCH-t 1, HAR 3, LightGBM 0; v1.3 64 / 72 | **win** |
| 3 | Hourly US stocks (40 stocks, 435 stock-years) | proven ahead on **40 / 40** (Kronos, LSTM, TCN), **10 / 10** (TimesFM), **39 / 39** (four classical rivals); best in **424 / 427** stock-years | v1.3 386 / 427; Kronos, LSTM, TCN, TimesFM 2.5, GARCH-t, HAR, LightGBM, XGBoost | **win** |
| 4 | Bars of 15, 60 and 240 minutes | best in **72 / 72**, **72 / 72** and **65 / 67**, proven on 15 of 15 markets each | v1.3 at 60 minutes 67 / 72, at 240 minutes 56 / 67 and proven on 7 of 15 | **win** |
| 4 | Bars of 1 day | best in **33 / 57** (v1.3 10); proven on 7 of 14 markets | GARCH-t 11, HAR 7, LightGBM 6 | **mixed** |
| 14 | Daily forecasts on 139 markets | ahead of v1.3 on **118 of 124** markets, ahead of EWMA-t, GARCH-t and GJR-t | LightGBM level, and ahead on government bonds | **mixed** |
| 5 | Return path after scheduled releases (284 events) | CRPS 11.69 bp, 90% interval covers **88.4%** | GARCH + events 11.61 bp (77.8%), and with the same interval recipe 11.73 bp (89.8%); LightGBM 13.01 (84.2%) | **on par** (test recipe, not part of `forecast()`) |
| 6 | Fresh synthetic worlds (128 worlds, 4 regimes) | first in **4 / 4** regimes | LightGBM, GARCH-t | **win** |
| 7 | False claims on noise | default **0 / 1,000**; all new questions **0 / 1,000** (at most 0.37% with 95% confidence; worlds of 180 days) | LightGBM 383 / 500; Event Study and LASSO 100% | **win** |
| 8 | Hidden patterns in one market (closed exam, 120 patterns) | **73 / 120** (`--exact`); 44 of 262 claims match nothing, after folding echoes 27 of 158 | v1.3 55 / 120 (24 of 136); practice worlds: v1.4 27 / 66, v1.3 18, LASSO 7, Event Study 6 | **win** |
| 9 | Synthetic market generator | composite rank **2.42**, first of 6 models; a plain block bootstrap is better (2.10 against 3.13 in a table of 7) | GARCH-t 2.83, GJR 2.99, EGARCH 3.52, RTS-GAN 4.33, TimeGAN 4.91 | **mixed** (same as v1.3; not a fresh test) |
| 10 | Patterns outside the vocabulary (opt-in `--oov`) | **51 / 116**, 0 of 51 wrong, 3.0% on noise | LightGBM 70 / 117, but 77% on noise | **mixed** (same as v1.3) |
| 11 | Known scheduled releases (5 macro markets) | employment **4 / 5** without a calendar, FOMC **4 / 5** with one, retail sales **0 / 5** | Event Study with calendar: 4, 4, 2 of 5 | **mixed** (same as v1.3) |
| 12 | Hidden forced seller (1,200 panels) | **9%** false calls on ordinary price changes, power 0.73, delay 18 hours | chi-square and LSTM: power 0.93, delay 6 hours, but false calls 100% | **mixed** (finds more weak sellers since 1.4.2; more exact, but slower and finds less) |
| 13 | Dating a start or stop | **43 / 72** within 10 days, 1 false alarm in 36 worlds (1.4: 37 and 5) | PELT 16 / 72 with 2 false alarms, BOCPD 0 / 72 | **win** (better since 1.5.0) |

Full tables, confidence intervals, and limits: [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md).

### The results that matter

<p align="center">
  <img src="https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/02_real_markets.jpg" alt="Forecasts of 15 real markets against classical rivals" width="49%">
  <img src="https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/03_deep_rivals.jpg" alt="Hourly US stocks against deep and classical rivals" width="49%">
</p>

**Forecasts of real markets.** On 5-minute bars across 15 markets, the engine has the best return forecast in 72 of 72 market-years and the best volatility forecast in 68 of 72. Version 1.4 adds a second model for the next bar and up to one hour; both models are averaged, with the better past scorer getting the larger weight (25% to 75%). Hourly, 4-hour, and daily bars also have new models: at 4 hours the lead is proven on 15 of 15 markets (compared to 7 in v1.3), and on daily bars v1.4 is best in 33 of 57 market-years (v1.3: 10).

**Against deep learning.** On hourly bars of 40 large US stocks (2005 to 2015, 435 stock-years) the density forecast of the engine is proven ahead of Kronos, LSTM and TCN on 40 of 40 stocks each, of TimesFM on 10 of 10, and of GARCH-t, HAR, LightGBM and XGBoost on 39 of 39. Limits: for the volatility of the next 7 hours Kronos is as good as the engine, and after extra training on these stocks it is better on most of them. All 40 are companies that survived.

![Hidden patterns](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/08_two_year_worlds.jpg)

**Finding hidden patterns.** The closed exam runs once on 160 unseen worlds: 120 with a single hidden pattern and 40 empty, with rules fixed beforehand. Version 1.4 finds 73 of the 120 patterns with `--exact` vs 55 for v1.3 (18 found only by v1.4, none only by v1.3), with zero claims on the 40 empty worlds. Discovery also now works on hourly and daily bars, where v1.3 missed almost everything (146 of 200 hidden patterns in made-up daily files vs 0 in v1.3).

### Where it fails

- **Wide quotes:** The scan can report a rule that nobody can trade if closing prices jump between bid and ask. The report then warns that the profit needs the first bar.
- **It does not build portfolios.** The engine tests single patterns after costs on data that the search did not use. It doesn't give any advice on what to buy and a pattern that has passed can stop at any time.
- **Daily bars** ([card 04](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/04_bar_sizes.jpg)): the lead is proven on 7/14 markets. The rule requires 80%.
- **Daily forecasts of government bonds** ([card 14](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/14_daily_forecasts.jpg)): LightGBM trained on all markets is better, with proof. It is also best in more single market-years (606 vs 497 out of 1,666).
- **Event bars** ([card 06](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/06_variance.jpg)): LightGBM is best on extreme 5-minute bars. It is best in 44 out of 72 market-years and MTE is best in 27.
- **Claims beside the pattern** ([card 08](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/08_two_year_worlds.jpg)): About one claim in six did not match a planted pattern. This was 44 out of 262 claims (v1.3: 24 out of 136) in the closed exam. Since 1.5.0 the report folds weaker copies of a rule: on the same worlds 158 main lines stay, and 27 of them match nothing. One of the 73 found patterns is then listed only as an echo. It is still difficult to identify calendar patterns. MTE found 9 out of 30.
- **False claims:** the final version had 0 false worlds in 1,000. The run before the last repair had 6 by default and 7 with `--exact`.
- **Retail sales dates** ([card 11](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/11_known_effects.jpg)): 0 of 5 markets.
- **Outside its vocabulary** ([card 10](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/10_unknown_kinds.jpg)): LightGBM captured more patterns: 70 out of 117 versus 51 out of 116. `--oov` made a claim on 3 of 12 real-crypto control slices, so it failed its written check (at most 2). It stays opt-in.
- **Synthetic generator** ([card 09](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/09_synthetic_generator.jpg)): a plain block bootstrap is better than all six models, the test stocks were used twice, and one-step prediction (TSTR loss 0.0100) trails GARCH-t (0.0023) and GJR-GARCH (0.0025).
- **Limits for large losses:** at 5 and 15 minutes the forecast fails the strict value-at-risk test on all 15 markets since large losses appear in clusters. At 4 hours 10 of 15 pass. The rivals are close to this: GARCH-t passes on 1 market at 5 and 15 minutes, 4 at 60 minutes (engine 3) and 8 at 4 hours.
- **Order-flow rules** are the weakest kind. In a test on later time of real coins (some of these markets had been looked at before) most of the 14 main ones did not hold later, while all 8 main price rules did.
- **The leak guard sees only a part.** The test of the finished table finds few hidden leaks (46 of 270 in a blind test). `mte.check_causal` found all 270, but it needs the function that makes your column. When your column joins another table, give that table with `side=`, so that its rows are cut at their own publication time too. Neither test can see revised values or a publication date that is wrong in the table.
- **Splits:** about one split in five is still missed (1.5.0 found 268 of 346 in a test on US stocks) and stays in the returns. About half of the missed ones are named in a note; `--splits drop` takes these out too. **Reverse splits** (fewer shares, a higher price) are taken out since 1.5.1 when the opening price shows the rise and fewer shares than usual are traded. Some are still missed, above all in thinly traded stocks, and the ratio is an estimate. Use adjusted prices when you can.
- **Bid prices:** a clock rule on bid prices can be only a wider spread. Two rules that earlier versions listed at the daily currency rollover are mostly this.
- **The test after costs has limits:** it does not correct for many rules (with 10 rules without any profit, about 22% of scans show at least one false TRADEABLE), each new check is one more chance for a false result (`--plan-years` helps), a fixed cost is wrong when the spread widens at the time of the rule, and the default entry includes the opening gap (use `fill="open"`).

## Install

MTE is a Python library (`import market_theory_engine`) with a command-line tool (`mte`), published on PyPI:

```bash
pip install market-theory-engine          # library + CLI
pipx install market-theory-engine         # CLI only, in its own isolated environment
uv pip install market-theory-engine       # with uv
```

From source or for development:

```bash
git clone https://github.com/MomenAhmed05/market-theory-engine && cd market-theory-engine
pip install -e ".[dev]"
```

Requires Python 3.10+. Core dependencies (installed automatically): `numpy`, `pandas` (2.x or 3.x), `scipy`, `pyarrow`, `numba`, `lightgbm`, `scikit-learn`, `threadpoolctl`, `matplotlib`. Numba will compile some numerical kernels the first time they are called (a few seconds once).

For the MCP server (use MTE from AI assistants):

```bash
pip install "market-theory-engine[mcp]"
```

Verify:

```bash
mte --version    # market-theory-engine 1.5.1
```

## Quick start

### One command: `mte check`

`mte check` downloads 5-minute bars from the Binance public data archive (free, no API key; Binance's data terms apply) or reads your own `.parquet` / `.csv` file, runs the scan and past-only forecast, prints plain-English verdicts, and writes JSON, a PNG verdict card, and optional Markdown/HTML reports.

```bash
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01
mte check ETHUSDT --market spot --days 120
mte check my_bars.parquet --date --report
mte check my_bars.parquet --cost-bp 10 --holdout-days 30
```

The report is short (made-up market with a rise at 09:00 UTC):

```text
mte 1.5.1 check | five

data       2025-01-01 .. 2025-03-06 23:55, 18,720 5-minute bars
coverage   21,600 rows read, no gaps
test       search to 2025-02-13 08:00, confirm on the unseen rest

PATTERNS   1 confirmed
  1  Every day at 09:00 UTC: price tends to rise over the next 15 minutes
     p < 1e-06 | unseen +51.3 bits
     5 bp cost: TRADEABLE, net 41.19 [35.67, 47.30] bp per trade, 10 trades, break-even 46.19 bp
  holdout  2025-03-07 .. 2025-03-16, 2,880 bars, not used by the search

RISK       15,840 bars forecast from the past only
  newest   2025-03-16 23:55: sd 9.1 bp, 95% range -18.4 .. +17.7 bp
  average  sd 8.9 bp, tail dof 5.0

saved      mte_check_out: five.json, five_findings.json, five_card.png
```

**Confirmed** means unlikely to be chance in this window and held on the unseen last third. It can stop at any time. **None confirmed** is not proof that no pattern exists. `mte --help` explains the words.

Tables may use commas, semicolons or tabs as delimiters, can contain standard column names (such as `Date`, `Adj Close`, `timestamp`, Unix times), and text numbers. The report lists every change made to your data on a `note` line.

Every report starts with a `coverage` line: rows read, rows dropped and gaps. A share split in unadjusted prices is taken out of the return when price, range and volume all look like one (a reverse split: when opening price and volume do); `--splits keep` or `--splits drop` changes that. When trades of a rule from the exact search hold a move above 50% in one bar, its line says so with a WARNING: the profit then contains a wild move or a fault in the file, so check the prices. Other rules also use the true moves after costs, but without this warning. A weaker copy of a rule is listed under it as an `echo` and is not counted as one more pattern. `mte check my_bars.parquet --power --cost-bp 10 --jobs 4` plants time-of-day and weekday patterns of known size in copies of your data and reports the size that the search finds in 80% of them (slow).

### Python

```python
import market_theory_engine as mte

# 1. Past-only Student-t density & multi-step variance forecast
fc = mte.forecast("bars.parquet", horizons=(12, 288))
print(fc.head())  # ts, mu_bp, sigma_bp, dof, var_bp2, var_12_bp2, var_288_bp2
# mu_bp, sigma_bp, dof and var_bp2 of a row are for the bar of that row, made before it starts.
# var_12_bp2 of a row is made at the close of that bar and covers the 12 bars after it.
# The rows go up to the last bar of the file. n_jobs=4 uses four cores and gives the same numbers.

# 2. Discover mechanisms in the most recent 730 days (daily bars: all history)
findings = mte.scan("bars.parquet")      # exact=True adds the new questions of 1.4
for item in findings["accepted"]:
    print(item["family"], "-", mte.describe(item))

# 3. Date when a mechanism started, stopped, or burst (segment-selective optional)
breaks = mte.date("bars.parquet", findings=findings, segment_selective=True)

# 4. Detect a hidden multi-day forced seller in a cross-sectional return panel (more names help most: 300 or more)
panel_res = mte.scan_panel(panel_returns, max_days=4, hours_per_day=6, reversion_filter=True)

# 5. Test each pattern after costs, only on days that the scan did not use
import pandas as pd
bars = pd.read_parquet("bars.parquet")
new = bars["ts"].max().normalize() - pd.Timedelta(days=30)
early = mte.scan(bars[bars["ts"] < new])
for item, t in zip(early["accepted"], mte.tradeable(bars, early, cost_bp=10, holdout_from=new)):
    print(mte.describe(item), t["verdict"], t.get("net_bp"))

# 6. Does your own column know the future? Give the function that makes it.
def add_columns(d):
    return d.assign(x_trend=d["close"] / d["close"].rolling(48).mean() - 1)
print(mte.check_causal(add_columns, bars)["result"])        # LOOKAHEAD, NO_LOOKAHEAD_FOUND or CANNOT_TEST

# The same for a column from a second table: give the table and the column with its publication time.
news = pd.DataFrame({"published": bars["ts"].iloc[::500], "surprise": range(len(bars.iloc[::500]))})
def add_news(d, tables):
    known = pd.merge_asof(d[["ts"]], tables["news"], left_on="ts", right_on="published")
    return d.assign(x_news=known["surprise"].to_numpy())
print(mte.check_causal(add_news, bars, side={"news": (news, "published")})["result"])

# 7. Fit and simulate realistic synthetic market bars (standalone / opt-in)
gen = mte.MTEGenV3().fit(bars)
synthetic = gen.simulate(bars["ts"], seed=42)
```

### Command-line subcommands

```bash
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01 --report
mte scan bars.parquet --exact -o findings.json            # all new questions of 1.4 (always on from bars of one hour)
mte scan bars.parquet --oov --days 730 -o findings.json
mte forecast bars.parquet --horizons 12,288 -o forecast.parquet
mte date bars.parquet --segment-selective -o breaks.json
mte panel residuals.npy --max-days 4 -o panel.json
mte generate bars.parquet --n-bars 20000 --seed 42 -o synthetic.parquet
```

### From an AI assistant (MCP)

With `market-theory-engine[mcp]` installed, `mte-mcp` exposes six tools: `mte_check`, `mte_check_file`, `mte_forecast`, `mte_date_file`, `mte_panel_file`, and `mte_scorecard`.

```json
{"mcpServers": {"mte": {"command": "mte-mcp"}}}
```

You can also browse the server's tools, check its quality score, or test it online on [Glama](https://glama.ai/mcp/servers/MomenAhmed05/market-theory-engine) with [MCP Inspector](https://glama.ai/mcp/inspector).

### Real vs tradeable (off by default)

A statistical pass does not guarantee a pattern clears trading costs. `mte.tradeable()` (or `mte check --cost-bp X --holdout-days H`, and the optional `cost_bp` / `holdout_days` arguments on MCP `mte_check` / `mte_check_file`) scores net basis points per firing **strictly on fresh holdout bars** after the scan window ends (`holdout_from > result["world_meta"]["end"]`). Without a fresh holdout, the verdict is always `NOT ASSESSED` (with same-window numbers stored only under `same_window`), preventing selection bias on the confirmation third. Supports flat or per-bar cost schedules, `fill="open"` (to test opening-gap effects), `force_offset`, and three 95% intervals: random blocks of days (`interval="bootstrap"`, the default), `"independent"` (the default up to 1.4.3) and Student-t (`"t"`).

**If you check the same data every month,** each check is a new chance to be lucky. In simulations a rule without any profit got TRADEABLE at least once in 24% to 61% of cases when the test was always the newest N days, and in 10% to 14% when the test kept its first day (1 to 10 years of monthly checks). So keep the first day, and use a larger `--holdout-days` each time. The report counts your checks and, when the test did not always start on the same day, names the day to keep. `--plan-years 3` says that you will check until three years of test days are there: the limit is then stricter, and 1.9% to 2.4% stay. The count is one small file on your computer without prices or names; `MTE_CHECKS=off` switches it off.

### Input data

A pandas DataFrame, `.parquet`, or `.csv` file with one row per bar:

| Column | Required | Meaning |
|--------|----------|---------|
| `ts` | yes | bar start timestamp in UTC on a 5-minute mark (aliases: `timestamp`, `time`, `datetime`, `date`) |
| `close` | yes | bar closing price |
| `ret` | no | simple return as a fraction; computed from `close` if omitted |
| `flow` | no | signed order flow (e.g. `(2 * taker_buy_vol - vol) / vol`); omitted -> returns-only mode |
| `open`, `high`, `low` | no | optional OHLC; enables causal Parkinson range volatility innovation when chosen by MDL |
| `volume`, `oi` | no | optional volume (used by the forecast on bars of 5 minutes to 4 hours) and open interest; both are also used by the opt-in out-of-vocabulary family |
| `x_NAME` | no | your own columns, for example news or positions: the value must be known at the close of its bar. Every scan searches for rules on them (on bars shorter than one hour, `--exact` asks more questions), warns when a column seems to know the future, and counts how many different columns you tried on the same prices |
| `caldays` | no | optional 0/1 flag marking custom scheduled event days (e.g. FOMC, earnings) for `DATED` |

Bars must be 5 minutes or a multiple of 5 minutes (for example `5m`, `15m`, `30m`, `60m`, `240m`, `1d`; shorter bars are joined to 5-minute bars) with at least 60 calendar days of history (daily bars: about one year). Missing bars are handled natively without imputation.

## How it works

```mermaid
flowchart TD
    A["Input bars: ts, close; optional open/high/low, flow, volume, oi, caldays, own x_ columns"] --> B["In-memory canonical grid (UTC epoch seconds, monthly blocks; native daily grid)"]
    B --> C["Causal baseline ladder B*: shortest prequential code across B1MT, B1MG, and 2-component asymmetric B2C x UTC/NY/LON"]
    C --> H["forecast(): past-only Student-t density, averaged with the short and long memory model (daily bars: that model alone) + multi-step variance"]
    C -.->|"MTEGenV3"| S["Synthetic market generator: calibrated asymmetric volatility, tails & seasonality"]
    C --> D["Search first 2/3: CLOCK-LOC, CLOCK-FLOC (harmonic-detrended), CLOCK-RET, PERIODIC, STATE-X, DATED (LOC+VOL); exact search with exact=True, always from 1-hour bars"]
    D --> E["Sequential null calibration on shifted / rotated copies (holiday-safe shifts, exact GPD fallback)"]
    E --> F["Confirm on unseen last 1/3: positive gain, null pass, positive in both halves, dedupe >50% overlap"]
    F --> G["Accepted readable programs -> date() break dating & fresh-holdout tradeable()"]
    C -.->|"scan(oov=True)"| O["Self-calibrating OOV family: 4-head LightGBM on residualized features + shift null (zero external pool)"]
    O -.-> G
    P["Cross-sectional return panel (days x hours x assets)"] --> Q["scan_panel(): Bayesian multi-day unwind vs shock + LOO-direction reversion filter"]
```

1. **In-memory time grid.** Intraday bars (`5m`, `15m`, `60m`, `240m`) sit on an in-memory UTC grid of complete days (a forecast also covers an unfinished last day) with daylight-saving-aware `UTC`, `New York`, and `London` time-of-day bins; daily bars stay on their native bar index. Every parameter used in month `b` is fitted strictly on earlier months `< b`.
2. **Causal baseline model (`B*`).** For returns (and signed order flow when provided), a ladder of past-only Student-t models (`B1MT`, `B1MG`, two-component asymmetric `B2C`/`B2CL`, plus optional causal Parkinson OHLC range innovation) is fitted across `UTC`/`NY`/`LON` seasonality profiles. Return forecasts **never** use contemporaneous same-bar flow. For the search, the shortest past-only code is selected as `B*`. `forecast()` averages the models by their past score, adds the new model of v1.4, and gives a Student-t density with an empirical-Bayes winsorized multi-step variance forecast.
3. **Program families.** Each family searches a typed grammar of readable rules on `B*` residuals:
   - `CLOCK-LOC` / `CLOCK-FLOC`: fixed clock times on returns or Fourier-detrended order flow (all days or weekday/calendar masks).
   - `CLOCK-RET`: clock slot conditioned on the sign of the trailing return.
   - `PERIODIC`: non-diurnal cycles from 1 to 48 hours (without cycles that meet 12 times of day or fewer).
   - `STATE-X`: past-only state thresholds (trailing returns, 1-day highs/lows, flow EMAs, round levels, volatility regimes, lagged shocks, and your own `x_` columns) screened with HAC variance and flow/volatility rivals.
   - `DATED`: return location **or volatility (`VOL`)** on `FIRST_FRIDAY`, `LAST_BUSINESS_DAY`, or user-supplied `caldays` event flags.
   - **Exact search** (`exact=True`, `mte scan --exact`; always on from bars of one hour): clock times and calendar days crossed with an earlier move, extreme moves and first breaks. It has its own test (flipping the sign of whole days), and its own budget for false claims (0.001).
4. **Sequential null calibration.** Every family re-runs its full search on shifted or rotated copies of the data (within-day rotations for clocks/cycles, 7–60 whole-day shifts for state/dated/clock-return, holiday-safe non-day-multiple shifts for confirmation) at `alpha = 0.01` split across families, with exact fallback when tail fits are heavy-tailed.
5. **Two-stage confirmation & deduplication.** Candidates found on the first two thirds are re-tested on the unseen last third and kept only if their gain is positive, their confirmation null passes, and their gain stays positive in **both halves** of the last third. Any program where more than 50% of episodes overlap is deduplicated.
6. **Self-calibrating out-of-vocabulary family (`scan(..., oov=True)`).** Opt-in 4-head LightGBM proposer on residualized features, distilled into multi-block threshold rules and tested on the unseen last third with an in-sample shift null, requiring **zero external reference pool and zero abstention**.
7. **Break dating, panel unwinds, and synthesis.** `date()` runs segment-selective scanning plus autocorrelation-safe block-permutation CUSUM to date starts, stops, and bursts with 90% CIs; `scan_panel(reversion_filter=True)` combines Bayesian multi-day unwind detection and a leave-one-out reversion classifier to reject permanent repricing; `MTEGenV3` is a standalone opt-in synthetic generator (`mte generate` or `MTEGenV3().fit(df).simulate(ts, seed=...)`) with the same asymmetric volatility and seasonality math (not used in `scan()` shift nulls).

Full architectural details and module map: [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md).

## Documentation

- [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md): all 15 comparisons with exact tables, confidence intervals, and caveats.
- [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md): baseline models, discovery families, null calibration, break dating, panel detector, and synthetic generator.
- [`docs/REPRODUCE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md): self-contained checks anyone can run locally.
- [`docs/figures/`](https://github.com/MomenAhmed05/market-theory-engine/tree/main/docs/figures): all 15 benchmark cards and the hero card.
- [`examples/quickstart.py`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/examples/quickstart.py): runnable example: forecast, and with `--scan` also the search and break dating.

## Contributing

Issues and pull requests are welcome. Run `ruff check src tests` and `pytest` before submitting.

## License

MIT. See [LICENSE](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE). Research software provided "as is", without warranty of any kind, including fitness for trading.
