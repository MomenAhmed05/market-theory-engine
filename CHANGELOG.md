# Changelog

## 1.3.1

Fixes only. The search, forecast, dating and panel methods are the same as in 1.3.0. A table of 220 command line cases (every command, every option, good and bad files) was run on both versions: 1.3.0 ended with a Python traceback in 67 of its 211 cases, 1.3.1 in none. For valid 5-minute, daily, weekly and monthly tables all result numbers are identical.

### Output
- All commands print one short style: data, test, patterns, cost, risk, files. Long explanations, engine code words, raw JSON and run times are gone from the screen. The JSON files keep everything.
- Dates are short, equal patterns are shown once, a p value is never shown as 0.
- `mte --help` explains the words of the report.
- Card: the cost line no longer covers the dates, the bar size is correct (it always said 5-minute), and the cost test days have their own color.
- Reports: the number of days is the number in your data (it was always the maximum window).

### Wrong results without a warning, now fixed
- An unknown name in `--families` gave "no pattern". It is now an error.
- `--horizons 0` gave a risk of 0. `--n-bars` 0 or less was ignored. `--start` and `--end` were ignored for files. Panels without numbers and tables without a price gave a result.
- For 15-minute to 4-hour bars the last complete day was always left out. It is used now, so results on these bars can change a little.
- Single broken prices (more than 3 times off for one bar) and prices of zero or below are left out and named in the report.
- A table longer than the window says which days are used.

### Known limit, now shown
- On bars of 1 hour or more the search misses most patterns: 0 of 30 strong hidden patterns in made-up markets, against 15 of 15 time-of-day patterns on 5- and 15-minute bars. The report says so when it finds nothing. The risk forecast is not affected.

### Errors
- Every wrong input gives one sentence and exit code 2, before the work starts: missing, empty or damaged files, unreadable times, missing columns, unusable output names, dates that are not dates, days in the future.
- MCP tools answer with a sentence and not with a Python error.
- File names in any script work in a Windows pipe. Ctrl+C stops without a traceback.

### Input
- Accepted now: semicolon or tab files, UTF-16, `Date` / `Adj Close` / `timestamp` and similar names, Unix times, day-first dates, text numbers, bar closing times, and bars below 5 minutes (joined to 5-minute bars). Each change is a `note` in the report.
- A text column no longer stops the run.
- Missing days of a coin download in parallel.

## 1.3.0

A ground-up rebuild of the forecasting, discovery, dating, panel, and synthetic generation engine with zero global state, zero temporary parquet I/O, full pandas 2.x and 3.x compatibility, and strictly causal return forecasts throughout.

### Forecasting & Volatility
- **Strictly causal return forecasts (fixes v1.2 order-flow leak):** v1.2 included contemporaneous same-bar `flow_t` inside the return location regression when a `flow` column was present. v1.3.0 strictly forbids contemporaneous flow in return predictions (lagged flow `<= t-1` only) and beats all rivals across every intraday timeframe cleanly.
- **Two-component asymmetric Beta-t-GARCH (`B2C` / `B2CL`) + empirical-Bayes shrinkage:** adds a fast/slow asymmetric score-driven volatility model, optional causal Parkinson OHLC range innovation selected by prequential code length, and empirical-Bayes winsorized moment variance (`eb_winsor`). Flips real 5-minute volatility forecasting (QLIKE) from `30/72` in v1.2 to **`69/72`** (`15/15` full markets), cuts hourly US stock mean QLIKE from `12.87` to **`1.85`**, and advances real 5-minute return density to **`72/72`** (`15/15` CI > 0) and fresh synthetic worlds to **Rank 1 in 4/4 regimes**.
- **Adaptive Conformal Inference for scheduled-release paths:** raises 90% interval coverage after US employment, retail sales, and FOMC releases from `69.4%` to **`88.4%`** while improving CRPS (`11.77 -> 11.69 bp`).
- **Native daily-bar support & ridge regularization:** avoids expanding daily bars onto a 5-minute grid, eliminates the 240-day warm-up discard, and reaches `40/65` strictly causal daily stream-years (`13/15` markets CI > 0 vs LightGBM).

### Mechanism Discovery & False-Claim Control
- **10× lower false-claim rate on realistic noise (`3.1% -> 0.30%`):** `3 of 1,000` false claims on fresh realistic-background noise worlds (95% CI `0.10–0.88%`) via causal `K=6` Fourier harmonic flow-seasonality detrending in `CLOCK-FLOC`, lagged flow-activity volatility rivals in `STATE-X`, removal of diurnal alias periods from `PERIODIC`, and exact Besag-Clifford fallback when GPD tail estimates become heavy-tailed.
- **Holiday-safe shift nulls:** fixes an infinite rejection-sampling loop when a trading block is exactly 2 days long.
- **Dated volatility kernel (`DATED` + `VOL`):** automatically discovers US Employment Report (`FIRST_FRIDAY 08:15–08:25 NY`) volatility spikes on **4 of 5** macro markets with zero external calendar (`0/5` in v1.2), and discovers **4/5** Employment and **4/5** FOMC releases when given a calendar with **0/15** false claims on shifted-date placebos.
- **Two-year discovery & state-triggered mechanisms (`STATE-X`) upgraded:** on the 72 two-year benchmark worlds, v1.3.0 matches `18/66` recall (~3× Event Study `6/66` and LASSO `7/66`) while slashing false accepts by >3× (`10/50 = 20.0% -> 3/49 = 6.1%`, Wilson UB `16.5%`), keeping `0/8` controls, and unlocking state triggers (`2/12` vs `0/12` in v1.2). On two dedicated fresh state sets, `STATE-X` recovers `10/72` with `100%` precision and `0/24` control false claims.
- **Self-calibrating out-of-vocabulary family (`--oov`, zero external pool, zero abstention):** replaces v1.2's 402-world reference pool with residualized 4-head LightGBM proposals, multi-block top-K rule distillation, and an in-sample shift null (`51/116 = 44.0%` recall, **`0/51 = 0.0%` wrong outputs**, `0/24` synthetic controls, `3.0%` realistic noise, `2.0%` unseen generator; `3/12` on real-crypto controls).

### New Capabilities & Product Layer
- **Structural break dating (`mte.date()` / `mte date`):** segment-selective clock scanner + autocorrelation-safe block-permutation CUSUM dates starts and stops within 10 days on **37/72 (`51%`)** two-year break worlds across three fresh sets (up from `0/23` in v1.2), with 90% confidence intervals.
- **Hidden forced-seller panel detector (`mte.scan_panel()` / `mte panel`):** ships the Bayesian multi-day unwind detector paired with a vectorized leave-one-out direction reversion filter (`reversion_filter=True`), cutting ordinary-repricing false alarms from `19%` to **`8%`** at default specificity (`2.3%` null FA, `18h` online delay vs `24h`) and Pareto-dominating v1.2 across the full operating curve (`87 ms/panel`).
- **Calibrated synthetic market generator (`mte.MTEGenV3` / `mte generate`):** fits asymmetric two-component volatility and empirical-Bayes intraday seasonality to simulate realistic return paths (`#1` composite rank `2.42`, 95% CI > 0 vs all 5 rivals across 20 tickers × 3 seeds).
- **Fresh-holdout `tradeable()` + Markdown/HTML reports + expanded MCP server:** enforces strict holdout separation (`holdout_from` / `mte check --holdout-days H`), supports per-bar cost vectors and `fill="open"`, adds offline Markdown/HTML reports (`mte check --report`), and expands `mte-mcp` to 6 tools (`mte_check`, `mte_check_file`, `mte_forecast`, `mte_date_file`, `mte_panel_file`, `mte_scorecard`).

---

## 1.2.3
- Added `mte check` (download Binance bars or read a local file -> plain-English verdicts + PNG card) and the initial `mte-mcp` server (4 tools).

## 1.2.2
- Fixed `KeyError: 'ABSF1'` in the confirm stage; published realistic-background noise false-claim rate (`33/1,060 = 3.1%`).

## 1.2.1
- Enabled returns-only inputs, strict 5-minute bar-size validation, and full-window scanning.
