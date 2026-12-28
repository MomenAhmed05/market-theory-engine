# Changelog

## 1.4.4

The answer after costs is more careful with few trades, and a profit per trade is shown beside the profit of the same trade at any time. The search and the forecasts do not change.

### Fixed
- **`tradeable()` was too optimistic in some cases.** Its 95% range treated days as independent and was too narrow in short test windows. On rules without profit, the wrong answer TRADEABLE came in 4.6% of made-up worlds with one trade a day over 10 days, and in 6.9% when the profit of one day follows the day before (link of 0.3). About 2.5% is expected. Now it is 2.4% and 3.7%, and at most 3.7% in 26 kinds of worlds. With one trade a day over 60 days or more almost nothing changes (3.2% before, 2.8% now).
- **How it works now:** the profit of each trade is split over the trading days on which it is open, and random blocks of days are drawn again.
- **One single trade could be TRADEABLE.** Its range had no width. Now a single trade, or trades on fewer than two days, give no range and the answer UNDETERMINED.

### New
- **"The same trade at any time":** `mte check`, `mte scan` and the reports show this number beside the profit per trade on unseen data. In a rising market every buyer earns, and this number shows how much. In the results it is `bp_any_time`.
- **`interval="independent"`** in `tradeable()` gives the range of version 1.4.3. The new field `block_days` shows the mean length of a block.

### Good to know
- Some rules that were TRADEABLE are now UNDETERMINED. A real profit is found in 63% of the worlds with 10 days (76% before), in 78% with 60 days (80% before) and in 59% with days linked by 0.3 (72% before). A longer test window helps: use `--holdout-days 60` or more when you have the data.
- The benchmark page has the hourly stock result by year. The lead over LightGBM is uneven: 0.31 bits per bar in 2008, 0.04 to 0.05 from 2010 to 2015.

## 1.4.3

Two faults in live forecasts are repaired, and the program is faster. There is no new search or forecast model, and the benchmark numbers do not change.

### Fixed
- **`forecast(..., horizons=...)`: wrong variance in the last rows of a file.** The engine did not know the usual size of moves in the hours after the end of the table. Example USDCHF, 15-minute bars, last row: 1.79 times the right value for the next hour, 0.94 for 6 hours and 0.36 for 24 hours. If you used the last rows for live work, run them again. Earlier rows were right.
- **`forecast()` left out the bars of an unfinished last day** and did not say so. It now goes up to the last bar of the file. `scan()` still uses complete days only.
- **`--oov`, first rows of a file:** three inputs were filled with later values: the open interest and two measures of the usual size of moves. Now only past values are used.
- **`--oov`, after the scan:** `date()` failed on a finding of this search.
- **`--oov`, help text:** it said that this option searches your own columns. That was wrong: it lets a learned model propose new kinds of rules. For your own `x_` columns use `--exact`, which is always on from 1-hour bars.
- **One clock search** used random numbers that changed with every start of the program. The same file now always gives the same result.

### Better
- **Faster, with the same numbers.** `forecast()` is 1.6 times faster on one core and 5.3 times on eight; `scan(exact=True)` is 1.3 times faster on one core and 2.3 times on eight (measured on one computer).
- **`n_jobs`** for `forecast()` and `scan()`: the number of cores. The result does not depend on it.

## 1.4.2

More weak forced sellers are found, faults in the check after costs are repaired, and wrong sentences on our pages are corrected.

### Better
- **`scan_panel(reversion_filter=True)` finds more weak sellers.** A faint push is now enough when the price comes back clearly. New panels, both versions on the same files: weak sellers 24.0% to 28.3% with 300 names, 19.8% to 29.7% with 100 names, 4.4% to 9.9% with 50 names. No seller of 1.4.1 is lost. False calls on ordinary price changes: 4.0% to 4.2%. **The test missed one limit that we wrote down before:** 9.0% false calls with 50 names and very strong news, 8.0% allowed (1.4.1: 8.6%). `threshold_bits=0.0` gives the old behaviour.

### Fixed
- **`tradeable()` on rules of the exact search** ignored `fill="open"`, a cost per bar, `force_offset` and `interval="t"`. All four work now. A rule that earns only in the overnight gap could look tradeable before.
- **Broken prices in a table whose index has repeated values** were named in the notes but not removed.
- **A panel that is too short** gave "nothing found". It now gives one clear sentence.
- **The written report of a panel** showed no start day.

### Corrected on our pages (the program did not change)
- **Card 5, releases:** our GARCH + events rival had an error for two currency pairs. Right: 11.61 bp and 77.8% (before: 11.55 and 80.3%). The good 90% interval of the engine comes from a recipe in the test, which `forecast()` does not have; GARCH with the same recipe is as good. The card shows no lead any more.
- **Card 9, generator:** the mean rank uses 8 measures, not 6. The numbers are the same.
- **Card 10, `--oov`:** the test ran this search alone, without the default questions.
- **Card 12, forced seller:** the row of the engine now shows what a user gets with all defaults: 9 false calls in 100 ordinary price changes and power 0.73 (1.4.1 in the same way: 8 and 0.72; the page said 8% and 0.74, with a threshold set on empty panels).
- **Card 13, dates:** the engine ran with `segment_selective=True`, which is not the default. PELT and BOCPD with richer input are not better (14 and at most 4 of 72).
- **Kronos, volatility of the next 7 hours:** the old numbers were one hour off. Right: median QLIKE 0.349 for the engine, 0.350 for Kronos, 0.292 for Kronos after extra training. The conclusion is the same.
- **Card 7, noise worlds:** the page did not say that each of the 1,000 worlds has 180 days, not two years.
- **Exact search:** the pages of 1.4.0 and 1.4.1 named "positions in proportion to an earlier move". This version does not have that question.

### Checked again
- **Card 8, hidden patterns:** the search of 1.4.2 makes the same claims as 1.4.0 in all 160 worlds of the closed exam (73 of 120 patterns, 44 of 262 claims match nothing, no claim in 40 empty worlds).

### Added
- The README says which bars each column of `forecast()` covers.

## 1.4.1

A repair of the forced-seller detector, and a new rival in the stock benchmark.

### Fixed
- **`scan_panel(reversion_filter=True)` called news a seller far too often.** Our page said 8%. The option gave 50.5% on new panels of the same kind, because it went on to weaker parts of a push after the best window was rejected. The AI-agent tool `mte_panel_file` has this option on by default. Now: 7.3%, and strong sellers are found in 73.0% of panels. **The price:** weaker sellers are found in 18.8% (1.4.0: 37.9%).
- **Panels that were centred before use.** When each market was centred on the whole file, news looked like a push that comes back. When it was centred on a short past, the scan found pushes in panels without any. The detector now centres each market itself.
- **`mte panel` had no filter for news.** It now has one and says when a push looks more like news. `--keep-news` gives the old behaviour.

### Changed
- `reversion_bits` has a new scale, and the default `reversion_threshold` is 1.35 (before: 0.83). If you set your own threshold, check it again.
- With `reversion_filter=False` the detector still reports every push over several days, news included.

### Added
- **Kronos-base** (102M parameters, pretrained on market data) in the test with 40 US stocks: the engine is proven ahead on 40 of 40 for the next hour. After extra training of Kronos on these stocks the lead is smaller (+0.15 bits, 35 of 40). For the volatility of the next 7 hours both are equally good, and Kronos is slightly better after that training.

## 1.4.0

Better forecasts at every bar size, and a search that finds more hidden patterns. Hourly, 4-hour and daily bars now work in full.

### New
- **New forecast for bars of 60 minutes to 4 hours, and for daily bars:** one model with short and long memory for each. It replaces the choice between many models. On 5- and 15-minute bars the model works together with the old one: their forecasts are averaged, and the better past score gets the larger share (25% to 75%). One broken price can no longer spoil the forecast for years.
- **New questions (`--exact`):** clock times and calendar days crossed with an earlier move, extreme moves and first breaks, and positions in proportion to an earlier move.
- **Bars of one hour or more:** the new questions are always on. Hourly bars, two years, 60 made-up markets for each hidden pattern: one hour of the day 28 found (before 0), one hour on one weekday 13 (0), reversal 40 (0), move after a large move 19 (0). Daily bars: 146 of 200 (0). False claims: 1 of 1,329 empty hourly worlds, 0 of 3,000 empty daily worlds.
- **Detection limit:** when nothing is found in a daily market, the report says how large a pattern must be to be found.
- **Late entry:** the report says how much of the profit is left when the trade starts one bar later, and warns when the first bar is needed.

### Measured
- Bars of 5 minutes: best volatility forecast in 68 of 72 market-years (v1.3 64); 15 minutes: 67 (v1.3 65).
- 60 minutes: best return forecast in 72 of 72 (v1.3 67). 240 minutes: 65 of 67 (v1.3 56), proven on 15 of 15 markets (v1.3 7). Hourly US stocks: 424 of 427 (v1.3 386).
- Daily forecasts: best in 33 of 57 market-years (v1.3 10). The rule of 80% is still missed.
- Closed exam with 120 hidden patterns: 73 found with `--exact`, v1.3 55. More claims match no pattern: 44 of 262 (v1.3 24 of 136).
- False claims on 1,000 new noise worlds: 0, also with all new questions (at most 0.37% with 95% confidence). The run before the repair of the cycle search had 6 and 7, an earlier test of 1.3 had 3.
- The GARCH-t and HAR rivals of the 1.3.0 benchmarks were set up too weakly. They are repaired, and all v1.3 numbers are corrected.

### Fixed
- **Round price levels** (`STATE-X`): the size of a level was set from the middle price of the whole table, which uses later prices. It now follows the price bar by bar.
- **`forecast()` in 1.3 used later data for one choice:** on intraday bars it picked its model by the score over the whole table. Now only earlier days count. The benchmark numbers of 1.3 are not affected, because they were made with past-only choices.
- **Cycle search:** cycles that meet only a few times of day (for example 64 bars of 5 minutes) are no longer searched. The normal daily habit of volatility looked like such a cycle and caused 3 of 6 false claims in 1,000 noise worlds.
- **Own event days on daily bars** (`caldays` with the new questions) were moved to other dates. They now keep their dates. Hourly and 5-minute tables were right.
- `forecast()` on a price that never changes says so. Before, it gave rows with a volatility of zero.
- **Tables with many missing bars** are read with the right bar size. Before, the size was the middle gap, which is too long when many bars are missing.
- The last day of a table is kept when it is complete. Before, hourly tables and stock tables always lost it.

### Corrected in the benchmark pages
Before this release all project notes were read again and compared with the public pages. These points were wrong or missing in earlier versions:
- BTC in the 5-minute test is the spot market, not a perpetual.
- Two "recurring effects" at the daily currency rollover are mostly a wider spread in bid prices.
- The generator is behind a plain block bootstrap, and its test stocks had been used before.
- `--oov` failed its written check on real-crypto controls (3 of 12, allowed 2), and 6 control worlds were not shown.
- The dating test said 0 of 23 for PELT and BOCPD. Our code for both was wrong, and they ran on another set than the engine. Repaired and on the same worlds: PELT 16 of 72, BOCPD 0 of 72, the engine 37 of 72.
- Chi-square and LSTM find forced sellers faster than the engine. The table said "n/a".
- The line "21 of 21 rules hold in both halves" is removed: the engine keeps only such rules, so it was always 100%.
- Best against the LSTM in 434, not 435, of 435 stock-years.

### Changed behaviour
- `forecast()` gives other numbers. The old way: `EngineConfig(short_bar_forecast_member="", intraday_forecast_member="", daily_forecast_member="")`.
- Daily tables use all history by default, not the last 730 days.

### Not changed
- Forecasts on 5- and 15-minute bars for one day ahead, `--oov`, the panel detector and the generator. Their losses stay: event bars, retail sales, unknown patterns.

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

## 1.3.0: correction of the benchmarks (23 December 2026)

No engine code changed. The GARCH-t and HAR rivals were set up too weakly, so some 1.3.0 results looked better than they are. The rivals were repaired and scored again:

- GARCH-t lost its last volatility value at the start of each month.
- GARCH-t, GARCH + events and HAR learned from filled bars at times when the market was closed.
- HAR used 288 bars as one day at every bar size.

What changed: daily bars `40/65` to **`11/65`**; 240-minute bars `62/67` to **`56/67`**, with the lead proven on 7 of 15 markets, so this size no longer passes; 60-minute bars `70/72` to **`67/72`**; 5-minute volatility `69/72` to **`64/72`**; the mean lead over GARCH-t on US hourly stocks `+1.39` to **`+0.13`**; scheduled releases from a win to **on par** with GARCH + events. The 5-minute and 15-minute return forecasts stay at `72/72`. The full table is in `docs/BENCHMARKS.md`. The 1.3.0 section below is corrected too.

## 1.3.0

A ground-up rebuild of the forecasting, discovery, dating, panel, and synthetic generation engine with zero global state, zero temporary parquet I/O, full pandas 2.x and 3.x compatibility, and strictly causal return forecasts throughout.

### Forecasting & Volatility
- **Strictly causal return forecasts (fixes v1.2 order-flow leak):** v1.2 included contemporaneous same-bar `flow_t` inside the return location regression when a `flow` column was present. v1.3.0 strictly forbids contemporaneous flow in return predictions (lagged flow `<= t-1` only) and beats all rivals across every intraday timeframe cleanly.
- **Two-component asymmetric Beta-t-GARCH (`B2C` / `B2CL`) + empirical-Bayes shrinkage:** adds a fast/slow asymmetric score-driven volatility model, optional causal Parkinson OHLC range innovation selected by prequential code length, and empirical-Bayes winsorized moment variance (`eb_winsor`). Flips real 5-minute volatility forecasting (QLIKE) from `30/72` in v1.2 to **`64/72`** (`15/15` full markets), cuts hourly US stock mean QLIKE from `12.87` to **`1.85`**, and advances real 5-minute return density to **`72/72`** (`15/15` CI > 0) and fresh synthetic worlds to **Rank 1 in 4/4 regimes**.
- **Adaptive Conformal Inference for scheduled-release paths:** raises 90% interval coverage after US employment, retail sales, and FOMC releases from `69.4%` to **`88.4%`** while improving CRPS (`11.77 -> 11.69 bp`).
- **Native daily-bar support & ridge regularization:** avoids expanding daily bars onto a 5-minute grid, eliminates the 240-day warm-up discard, and reaches `11/65` strictly causal daily stream-years (`13/15` markets CI > 0 vs LightGBM).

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
