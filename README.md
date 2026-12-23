# Market Theory Engine

[![Python](https://img.shields.io/badge/python-3.10%2B-1f6f8b)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE)
[![Version](https://img.shields.io/badge/version-1.3.1-2dd4bf)](https://github.com/MomenAhmed05/market-theory-engine/blob/main/pyproject.toml)

**Find the market patterns that survive a fair test. Date when they start or stop. Every loss published.**

Market Theory Engine (MTE) is an open-source Python library and CLI for financial time series. On 5-minute to daily bars it:

1. **Forecasts** full past-only Student-t return densities and calibrated multi-step variance (`forecast()`).
2. **Discovers** small, readable mechanisms — clock times, calendar releases, cycles, state thresholds, and opt-in out-of-vocabulary rules — keeping only patterns that beat scrambled copies of the same data and hold on the unseen last third (`scan()`).
3. **Dates** structural breaks when a mechanism turns on, shuts off, or bursts, with permutation p-values and 90% confidence intervals (`date()`).
4. **Detects** hidden multi-day forced unwinds in cross-sectional return panels while rejecting ordinary permanent repricing (`scan_panel()`).
5. **Checks tradeability** after explicit round-trip trading costs strictly on fresh holdout bars the scan never saw (`tradeable()`).
6. **Synthesizes** realistic intraday/hourly return paths calibrated to your market's asymmetric volatility, tails, and intraday seasonality (`MTEGenV3`).

![MTE hero card](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/hero-card-1280x640.png)

**[Quick start](#quick-start) · [All 15 comparisons](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md) · [Where it loses](#where-it-fails) · [How it works](#how-it-works) · [Check it yourself](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md)**

- **3 of 1,000 realistic-background noise datasets (`0.30%`, 95% CI `0.10–0.88%`):** 10× lower false-claim rate than v1.2 (`3.1%`) on noise with volatility clustering, intraday volatility profiles, and intraday order-flow seasonality.
- **Best return-density forecast in 72 of 72 market-years and best volatility forecast (QLIKE) in 69 of 72 market-years** against GARCH-t, HAR, and LightGBM quantile regression (15 real markets, 2010–2023; strictly causal — no contemporaneous flow in return forecasts; 95% paired lead above zero on all 15 markets).
- **Ahead of LSTM and TCN on all 40 hourly US stocks** (435 stock-years, mean QLIKE `1.85` vs `3.15–3.32`), and **10 of 10** one-year stocks against zero-shot TimesFM 2.5.
- **Breaks dated within 10 days in 37 of 72 two-year break worlds (`51%`)** across three independent test sets (up from `0 of 23` in v1.2); **auto-discovers US Employment Report volatility spikes on 4 of 5 macro markets with zero calendar given** (up from `0 of 5` in v1.2).
- **Published losses:** daily-bar forecasting (`40 of 65` market-years), event-bar return density (`26 of 72`, behind LightGBM `44 of 72`), Retail Sales calendar discovery (`0 of 5` due to single-step competition with NFP), and lower out-of-vocabulary recall than LightGBM on pure flow-persistence rules. See [Where it fails](#where-it-fails).

```bash
pip install market-theory-engine
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01     # download, test, print verdicts, draw card
```

Benchmark results are run by the author on pre-specified rules; [check the engine yourself](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md). Research software, not investment advice.

## Benchmarks vs competitors (v1.3.0)

![Overview](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/01_overview.jpg)

Fifteen comparisons, fixed in advance. Every number below comes from **v1.3.0** with strictly causal forecasts. Verdicts match the scorecard ([`docs/figures/14_scorecard.jpg`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/14_scorecard.jpg)).

| # | Comparison | Engine (v1.3.0) | Best rival | Verdict |
|---|------------|-----------------|------------|---------|
| 1 | Return density forecast, real 5-minute data (72 market-years) | best in **72 / 72** (15/15 CI > 0) | GARCH-t, HAR, LightGBM (0 / 72) | **win** |
| 2 | Volatility forecast, real 5-minute data (QLIKE, 72 market-years) | best in **69 / 72** (15/15 full markets) | HAR 2 / 72, LightGBM 1 / 72 | **win** |
| 3 | Hourly US stocks vs deep models (40 stocks, 435 stock-years) | ahead on **40 / 40** vs LSTM & TCN (mean QLIKE 1.85); **10 / 10** vs TimesFM | LSTM (3.32), TCN (3.15), TimesFM 2.5 | **win** |
| 4 | Other bar sizes (15m, 60m, 240m, 1d; 15 markets) | on par: **72/72, 70/72, 62/67** D & **66/72, 68/72, 59/67** F; daily **40/65** | GARCH-t, HAR, LightGBM | **on par** (daily loses) |
| 5 | Return path after scheduled releases (284 test events) | CRPS **11.69 bp**, 90% coverage **88.4%** | GARCH+events 12.02 (71.8%), LightGBM 13.01 (84.2%) | **win** |
| 6 | Fresh synthetic worlds (128 worlds, 4 regimes) | **Rank 1 in 4 / 4** regimes | LightGBM, GARCH-t | **win** |
| 7 | False claims on realistic-background noise (1,000 fresh worlds) | **3 / 1,000 (0.30%)**, 95% CI 0.10–0.88% | v1.2: 3.1%; Event Study / LASSO: 100% on controls | **win** |
| 8 | Discovery, two-year worlds (66 planted, 8 controls) | **18 / 66** (`3/49 = 6.1%` false, **0/8** controls; state **2/12** + **10/72** fresh) | LASSO 7 / 66 (123 false, 2/8 ctl), Event Study 6 / 66 | **win** |
| 9 | Calibrated synthetic market generator (20 hourly tickers × 3 seeds) | **#1 composite rank 2.42**, 95% CI > 0 vs all 5 rivals | GARCH-t 2.83, GJR 2.99, EGARCH 3.52, TimeGAN 4.91 | **win** (predictive TSTR trails GARCH/GJR) |
| 10 | Mechanisms outside the vocabulary (opt-in `--oov`, zero pool, 874 fresh worlds) | **51 / 116 (44%)**, **0 / 51 wrong**, 3.0% noise, 2.0% unseen gen, 3/12 real-crypto ctl | LightGBM ~60% recall, 77% noise, 100% unseen gen | **mixed** (0% wrong, lower recall, 3/12 crypto ctl) |
| 11 | Known scheduled releases (employment, FOMC, retail; 5 macro markets) | **4 / 5** NFP zero-calendar; **4 / 5** NFP & **4 / 5** FOMC with calendar (**0 / 15** placebos); Retail **0 / 5** | Event study with calendar: 4, 4, 2 of 5 | **mixed** (wins NFP & FOMC, misses Retail) |
| 12 | Known clock-time volatility (London fix, London open, crypto quarter-hours) | ratio realized/predicted **0.99–1.02** (fix/open), **1.04–1.07** (QH) | — | **priced** |
| 13 | Hidden forced seller (1,200 synthetic panels) | **8%** repricing false calls at default specificity (`0.81` online power, `18h` delay); **0.84** power at matched 19% repricing FA | Chi-square / LSTM 0.93 power, 100% repricing FA | **win** (Pareto-dominates v1.2) |
| 14 | Dating a start or stop (3 fresh sets, 72 two-year break worlds, 36 controls) | **37 / 72 (51%)** within 10 days (starts 24/36, stops 13/36); **5 / 36** control false breaks | v1.2, PELT, BOCPD: 0 / 23 | **win** |
| 15 | Cross-market recurrence & stability (20 real markets) | **4 of 7** explanations recur across 3–4 markets; **21 / 21 (100%)** stable in both halves | v1.2: 1 of 9 recurring | **win** |

Full tables, confidence intervals, and caveats: [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md).

### The results that matter

![The real markets](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/02_real_markets.jpg)

**Return and volatility forecasts on real 5-minute data.** Across 15 real markets (FX, gold, Nasdaq futures, SPY, and nine crypto perpetuals, 2010–2023), v1.3.0 wins return density (`D`) in **72 of 72** market-years (with 95% paired intervals above zero on all 15 markets) and flips volatility forecasting (`F`, QLIKE) from a v1.2 loss (`30 of 72`) to a decisive win (**69 of 72**, 15 of 15 full markets). All v1.3.0 return forecasts are strictly causal — fixing a contemporaneous order-flow leak present in v1.2 on flow-bearing markets. On extreme event bars alone (`E`), v1.3.0 trails LightGBM (`26 of 72` vs `44 of 72`).

![The deep rivals](https://raw.githubusercontent.com/MomenAhmed05/market-theory-engine/main/docs/figures/03_deep_rivals.jpg)

**Hourly US stocks against deep models.** Across 40 large-cap US stocks (2005–2015, 435 stock-years), v1.3.0 beats a canonical LSTM and a TCN on **40 of 40** stocks in both return density (95% CI > 0 on every stock) and volatility (`40 of 40` full stocks; mean QLIKE `1.85` vs `3.15` TCN and `3.32` LSTM), and beats zero-shot TimesFM 2.5 on **10 of 10** stocks.

**Discovery, break dating, and zero-pool OOV.** On 72 two-year synthetic worlds, v1.3.0 recovers **18 of 66** planted mechanisms — nearly 3× Event Study (`6/66`) and LASSO (`7/66`, 123 false finds, 2/8 controls) — while cutting false accepts by more than 3× vs v1.2 (`3 of 49 = 6.1%` vs `10 of 50 = 20.0%`), keeping `0 of 8` controls, and unlocking state triggers (`2 of 12` here; `10 of 72` with `0 of 24` controls on two dedicated fresh state sets). On 1,000 fresh realistic-background noise worlds, the default engine makes false claims in just **3 of 1,000 (`0.30%`)**, down 10× from `3.1%` in v1.2. On 20 real markets it automatically finds the US Employment Report volatility spike (`FIRST_FRIDAY 08:15–08:25 NY`) on **4 of 5** macro streams with zero external calendar, finds **4** distinct mechanisms recurring across 3–4 independent markets, and holds `21 of 21` (`100%`) positive across both confirmation halves. On two-year break-dating worlds it dates **37 of 72 (`51%`)** starts and stops within 10 days (vs `0 of 23` in v1.2).

### Where it fails

- **Daily bars** ([card 04](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/04_bar_sizes.jpg)): intraday bar sizes (`5m`, `15m`, `60m`, `240m`, `1h US`) are all on par (`93–100%` of market-years won), but daily bars win `40 of 65` market-years (`10 of 15` markets with 95% CI > 0 against all rivals, `13 of 15` against LightGBM) and lose full-span density on EURGBP and EURUSD.
- **Event-bar log score (`E`)** ([card 06](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/06_variance.jpg)): on real 5-minute data, LightGBM quantile regression still leads on extreme event bars (`44 of 72` vs `26 of 72`), and on hourly US stocks GARCH-t leads event-bar density (`298 of 395` stock-years).
- **Retail Sales calendar discovery** ([card 11](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/11_known_effects.jpg)): given a release calendar, v1.3.0 finds US Employment (`4 of 5`) and FOMC (`4 of 5`) with `0 of 15` false alarms on shifted-date placebos, but finds `0 of 5` for Retail Sales because the dated family picks a single strongest calendar rule and First-Friday employment reports outscore Retail Sales on US-exposed markets.
- **Outside its vocabulary (opt-in `--oov`)** ([card 10](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/10_unknown_kinds.jpg)): v1.3.0 replaces v1.2's 402-world reference pool and abstention gate with a self-calibrating residual shift null. On 874 fresh worlds it reaches `44.0%` recall (`51 of 116`) with **0% wrong outputs (`0 of 51`)**, `0 of 24` synthetic controls, `3.0%` on realistic noise, and `2.0%` on an unseen generator — but trails LightGBM (`~60%` recall, `77–100%` false claims) on persistent order-flow mechanisms, and triggered on `3 of 12` real-crypto background control slices (`0 of 12` volatility head, `3 of 12` return/flow heads).
- **Hard state-triggered mechanisms** ([card 08](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/08_two_year_worlds.jpg)): v1.3.0 unlocks state triggers cleanly (`2 of 12` on the two-year benchmark vs `0 of 12` in v1.2, and `10 of 72` with `100%` precision and `0 of 24` controls across two dedicated fresh state sets), but still misses subtle/weak state rules.
- **Synthetic generator TSTR predictive loss** ([card 09](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/figures/09_synthetic_generator.jpg)): `MTEGenV3` ranks `#1` overall (`2.42` composite, 95% CI > 0 vs all 5 rivals) with the lowest discriminator, kurtosis, tail-index, and leverage errors, but its train-on-synthetic/test-on-real (TSTR) one-step GRU loss (`0.0100`) still trails plain GARCH-t (`0.0023`) and GJR-GARCH (`0.0025`).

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

Requires Python 3.10+. Core dependencies (installed automatically): `numpy`, `pandas` (2.x or 3.x), `scipy`, `pyarrow`, `numba`, `lightgbm`, `scikit-learn`, `matplotlib`. Numba compiles a few numerical kernels on first use (takes a few seconds once).

For the MCP server (use MTE from AI assistants):

```bash
pip install "market-theory-engine[mcp]"
```

Verify:

```bash
mte --version    # market-theory-engine 1.3.1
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
mte 1.3.1 check | five

data       2025-01-01 .. 2025-03-06 23:55, 18,720 5-minute bars
test       search to 2025-02-13 08:00, confirm on the unseen rest

PATTERNS   1 confirmed
  1  Every day at 09:00 UTC: price tends to rise over the next 15 minutes
     p < 1e-06 | unseen +51.3 bits
     5 bp cost: TRADEABLE, net 41.19 [36.63, 46.09] bp per trade, 10 trades, break-even 46.19 bp
  holdout  2025-03-07 .. 2025-03-16, 2,880 bars, not used by the search

RISK       15,840 bars forecast from the past only
  newest   2025-03-16 23:55: sd 8.9 bp, 95% range -18.1 .. +17.3 bp
  average  sd 8.9 bp, tail dof 5.1
```

**Confirmed** means unlikely to be chance in this window and held on the unseen last third. It can stop at any time. **None confirmed** is not proof that no pattern exists. The search is made for 5- and 15-minute bars; on bars of 1 hour or more it misses most patterns, and the report says so. `mte --help` explains the words.

Tables can use commas, semicolons or tabs, usual column names (`Date`, `Adj Close`, `timestamp`, Unix times) and text numbers. The report names every change to your data in a `note` line.

### Python

```python
import market_theory_engine as mte

# 1. Past-only Student-t density & multi-step variance forecast
fc = mte.forecast("bars.parquet", horizons=(12, 288))
print(fc.head())  # ts, mu_bp, sigma_bp, dof, var_bp2, var_12_bp2, var_288_bp2

# 2. Discover mechanisms in the most recent 730 days
findings = mte.scan("bars.parquet")
for item in findings["accepted"]:
    print(item["family"], "-", mte.describe(item))

# 3. Date when a mechanism started, stopped, or burst (segment-selective optional)
breaks = mte.date("bars.parquet", findings=findings, segment_selective=True)

# 4. Detect a hidden multi-day forced seller in a cross-sectional return panel
panel_res = mte.scan_panel(panel_returns, max_days=4, hours_per_day=6, reversion_filter=True)

# 5. Fit and simulate realistic synthetic market bars (standalone / opt-in)
import pandas as pd
bars = pd.read_parquet("bars.parquet")
gen = mte.MTEGenV3().fit(bars)
synthetic = gen.simulate(bars["ts"], seed=42)
```

### Command-line subcommands

```bash
mte check BTCUSDT --start 2022-10-01 --end 2023-01-01 --report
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

You can also view the server on [Glama](https://glama.ai/mcp/servers/MomenAhmed05/market-theory-engine) to browse its tools, inspect its quality score, or test it online with [MCP Inspector](https://glama.ai/mcp/inspector).

### Real vs tradeable (off by default)

A statistical pass does not guarantee a pattern clears trading costs. `mte.tradeable()` (or `mte check --cost-bp X --holdout-days H`, and the optional `cost_bp` / `holdout_days` arguments on MCP `mte_check` / `mte_check_file`) scores net basis points per firing **strictly on fresh holdout bars** after the scan window ends (`holdout_from > result["world_meta"]["end"]`). Without a fresh holdout, the verdict is always `NOT ASSESSED` (with same-window numbers stored only under `same_window`), preventing selection bias on the confirmation third. Supports flat or per-bar cost schedules, `fill="open"` (to test opening-gap effects), `force_offset`, and bootstrap or Student-t confidence intervals.

### Input data

A pandas DataFrame, `.parquet`, or `.csv` file with one row per bar:

| Column | Required | Meaning |
|--------|----------|---------|
| `ts` | yes | bar start timestamp in UTC on a 5-minute mark (aliases: `timestamp`, `time`, `datetime`, `date`) |
| `close` | yes | bar closing price |
| `ret` | no | simple return as a fraction; computed from `close` if omitted |
| `flow` | no | signed order flow (e.g. `(2 * taker_buy_vol - vol) / vol`); omitted -> returns-only mode |
| `open`, `high`, `low` | no | optional OHLC; enables causal Parkinson range volatility innovation when chosen by MDL |
| `volume`, `oi` | no | optional volume and open interest (used by the opt-in out-of-vocabulary family) |
| `caldays` | no | optional 0/1 flag marking custom scheduled event days (e.g. FOMC, earnings) for `DATED` |

Bars must be 5 minutes or a multiple of 5 minutes (`5m`, `15m`, `60m`, `240m`, `1d`) with at least 60 calendar days of history. Missing bars are handled natively without imputation.

## How it works

```mermaid
flowchart TD
    A["Input bars: ts, close; optional open/high/low, flow, volume, oi, caldays"] --> B["In-memory canonical grid (UTC epoch seconds, monthly blocks; native daily grid)"]
    B --> C["Causal baseline ladder B*: shortest prequential code across B1MT, B1MG, and 2-component asymmetric B2C x UTC/NY/LON"]
    C --> H["forecast(): past-only Student-t density + empirical-Bayes winsorized multi-step variance"]
    C -.->|"MTEGenV3"| S["Synthetic market generator: calibrated asymmetric volatility, tails & seasonality"]
    C --> D["Search first 2/3: CLOCK-LOC, CLOCK-FLOC (harmonic-detrended), CLOCK-RET, PERIODIC, STATE-X, DATED (LOC+VOL)"]
    D --> E["Sequential null calibration on shifted / rotated copies (holiday-safe shifts, exact GPD fallback)"]
    E --> F["Confirm on unseen last 1/3: positive gain, null pass, positive in both halves, dedupe >50% overlap"]
    F --> G["Accepted readable programs -> date() break dating & fresh-holdout tradeable()"]
    C -.->|"scan(oov=True)"| O["Self-calibrating OOV family: 4-head LightGBM on residualized features + shift null (zero external pool)"]
    O -.-> G
    P["Cross-sectional return panel (days x hours x assets)"] --> Q["scan_panel(): Bayesian multi-day unwind vs shock + LOO-direction reversion filter"]
```

1. **In-memory time grid.** Intraday bars (`5m`, `15m`, `60m`, `240m`) sit on an in-memory UTC grid of complete days with daylight-saving-aware `UTC`, `New York`, and `London` time-of-day bins; daily bars stay on their native bar index. Every parameter used in month `b` is fitted strictly on earlier months `< b`.
2. **Causal baseline model (`B*`).** For returns (and signed order flow when provided), a ladder of past-only Student-t models (`B1MT`, `B1MG`, two-component asymmetric `B2C`/`B2CL`, plus optional causal Parkinson OHLC range innovation) is fitted across `UTC`/`NY`/`LON` seasonality profiles. Return forecasts **never** use contemporaneous same-bar flow. The shortest prequential code is selected as `B*`, and `forecast()` pairs its Student-t density with an empirical-Bayes winsorized multi-step variance forecast.
3. **Program families.** Each family searches a typed grammar of readable rules on `B*` residuals:
   - `CLOCK-LOC` / `CLOCK-FLOC`: fixed clock times on returns or Fourier-detrended order flow (all days or weekday/calendar masks).
   - `CLOCK-RET`: clock slot conditioned on the sign of the trailing return.
   - `PERIODIC`: non-diurnal cycles from 1 to 48 hours (excluding exact day divisors and diurnal aliases).
   - `STATE-X`: past-only state thresholds (trailing returns, 1-day highs/lows, flow EMAs, round levels, volatility regimes, lagged shocks) screened with HAC variance and flow/volatility rivals.
   - `DATED`: return location **or volatility (`VOL`)** on `FIRST_FRIDAY`, `LAST_BUSINESS_DAY`, or user-supplied `caldays` event flags.
4. **Sequential null calibration.** Every family re-runs its full search on shifted or rotated copies of the data (within-day rotations for clocks/cycles, 7–60 whole-day shifts for state/dated/clock-return, holiday-safe non-day-multiple shifts for confirmation) at `alpha = 0.01` split across families, with exact fallback when tail fits are heavy-tailed.
5. **Two-stage confirmation & deduplication.** Candidates found on the first two thirds are re-tested on the unseen last third and kept only if their gain is positive, their confirmation null passes, and their gain stays positive in **both halves** of the last third. Programs overlapping by more than 50% of episodes are deduplicated.
6. **Self-calibrating out-of-vocabulary family (`scan(..., oov=True)`).** Opt-in 4-head LightGBM proposer on residualized features, distilled into multi-block threshold rules and tested on the unseen last third with an in-sample shift null — requiring **zero external reference pool and zero abstention**.
7. **Break dating, panel unwinds, and synthesis.** `date()` runs segment-selective scanning plus autocorrelation-safe block-permutation CUSUM to date starts, stops, and bursts with 90% CIs; `scan_panel(reversion_filter=True)` pairs Bayesian multi-day unwind detection with a leave-one-out reversion classifier to reject permanent repricing; `MTEGenV3` is a standalone opt-in synthetic generator (`mte generate` or `MTEGenV3().fit(df).simulate(ts, seed=...)`) sharing the same asymmetric volatility and seasonality math (not used inside `scan()`'s shift nulls).

Full architectural details and module map: [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md).

## Documentation

- [`docs/BENCHMARKS.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md): all 15 comparisons with exact tables, confidence intervals, and caveats.
- [`docs/ARCHITECTURE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/ARCHITECTURE.md): baseline models, discovery families, null calibration, break dating, panel detector, and synthetic generator.
- [`docs/REPRODUCE.md`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/REPRODUCE.md): self-contained checks anyone can run locally.
- [`docs/figures/`](https://github.com/MomenAhmed05/market-theory-engine/tree/main/docs/figures): all 14 benchmark cards and the hero card.
- [`examples/quickstart.py`](https://github.com/MomenAhmed05/market-theory-engine/blob/main/examples/quickstart.py): runnable example covering forecasting, scanning, and break dating.

## Contributing

Issues and pull requests are welcome. Run `ruff check src tests` and `pytest` before submitting.

## License

MIT. See [LICENSE](https://github.com/MomenAhmed05/market-theory-engine/blob/main/LICENSE). Research software provided "as is", without warranty of any kind, including fitness for trading.
